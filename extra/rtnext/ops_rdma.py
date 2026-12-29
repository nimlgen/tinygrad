from __future__ import annotations
from typing import Any, cast
import ctypes, functools, struct
from tinygrad.device import Allocator, Buffer, BufferStorage, Compiled, Device, HOST_DEVS, host_of
from tinygrad.dtype import AddrSpace, dtypes, DType
from tinygrad.helpers import ceildiv, round_up, to_name, to_tuple, unwrap
from tinygrad.runtime.autogen import bnxt
from extra.rtnext.drivers.bnxt import PCI_IDS, State, state_for, bnxt_init, bnxt_fini, bnxt_register_mem, bnxt_unregister_mem
from extra.rtnext.drivers.bnxt import BNXTQP, qp_create, qp_connect, db_value, send_wqe, recv_wqe, WQE_SIZE, RING_ENTRIES, CQ_ENTRIES, MTU
from extra.rtnext.support.system import pci_list, pci_open, host_paddrs, host_unmap, host_link, bus_addr, filter_visible_devices, flock_acquire
from tinygrad.engine.realize import run_linear
from tinygrad.uop.ops import KernelInfo, UOp

RDMA_CHUNK = 1 << 30 # a wqe length is 32 bits

def rdma_nics() -> list[tuple[str, int]]: # opening a card removes its other functions
  return filter_visible_devices([(name, pci_id) for name, pci_id in pci_list(*PCI_IDS) if name.endswith(".0")], "RDMA")

class BNXTIface:
  def __init__(self, dev:RDMADevice, dev_id:int):
    self.count, (self.name, _) = len(nics:=rdma_nics()), nics[dev_id]
    self.host_dev = Device.canonicalize(f"{host_of()}:{dev_id}")

    flock_acquire(f"bnxt_{self.name}.lock")
    state = Buffer(host_of(), sz:=ctypes.sizeof(State), initial_value=bytes(sz))
    self.state = State.from_address(state.host.addr)
    self.bars = pci_open(self.name, self.state, 2)
    Compiled.link_bufs |= {to_name(self.host_dev, n): b for n, b in (("bnxt_state", state), ("bnxt_mmio", self.bars[0]))}
    bnxt_init(self)

  def run(self, fn): run_linear(host_link(fn(state_for(self.host_dev))), update_stats=False)
  def device_fini(self): bnxt_fini(self)

class BNXTAllocator(Allocator['RDMADevice']):
  def _map(self, buf:Buffer) -> BufferStorage: # a memory region over the buffer's pages, keyed at the address its device has it at
    size, name = round_up(buf.nbytes, 0x1000), buf.device.split(":")[0]
    if host:=name in HOST_DEVS: paddrs, log_page = host_paddrs(buf._buf, size), 12
    else:
      # the nic reaches vram over pcie: the bar, even where gpus reach each other over xgmi
      iface = cast(Any, Device[buf.device]).iface
      vram, paddr = (iface.bars[0], buf.meta) if name == "AMD" else (iface.bars[1], buf.meta.hMemory)
      align = buf._buf | (first:=bus_addr(vram) + paddr)
      log_page = max(l for l in (12, 13, 16, 18, 20, 21, 22, 30) if not align & ((1 << l) - 1)) # the page sizes the nic has
      paddrs = list(range(first, first + size, 1 << log_page))
    key = bnxt_register_mem(self.dev.iface, paddrs, size, log_page, va=buf._buf)
    return BufferStorage(key, (key, (paddrs[0], size) if host else None))
  def _offset(self, buf, size:int, offset:int): return buf
  def _unmap(self, mapping:BufferStorage):
    key, host_mem = mapping.meta
    bnxt_unregister_mem(self.dev.iface, key)
    if host_mem is not None: host_unmap(*host_mem)

@functools.cache
def rdma_nic_for(dev, anchor) -> RDMADevice|None: # the closest nic to the anchor
  def bus(name:str) -> int: return int(name.split(":")[1], 16)
  dists = [abs(bus(name) - bus(anchor.iface.name)) for name, _ in rdma_nics()]
  return cast(RDMADevice, Device[f"RDMA:{dists.index(min(dists))}"]) if dists else None

class RDMADevice(Compiled):
  ifaces = [BNXTIface]

  def __init__(self, device:str):
    self.iface = self._select_iface(device)
    super().__init__(device, BNXTAllocator(self), None)
  def synchronize(self, timeout:int|None=None): pass

# *****************
# UOps implementation

@functools.cache
def rdma_qp(pair:tuple[str, str]) -> dict[str, BNXTQP]:
  # one qp per gpu pair
  nics = [unwrap(rdma_nic_for(Device[d], Device[min(pair)])) for d in pair]
  qps = {nic.device: qp_create(nic.iface) for nic in nics}
  for nic, q in zip(nics, qps.values()):
    bufs = {name: getattr(q, name).ring for name in ("sq", "rq", "scq", "rcq")} | {"db": nic.iface.doorbell}
    bufs |= {name: Buffer(host_of(), 8, initial_value=bytes(8)) for name in ("sq_seq", "rq_seq", "psn")}
    Compiled.link_bufs |= {to_name(nic.device, *pair, n): b for n, b in bufs.items()}
  for a, b in (nics, nics[::-1]): qp_connect(a.iface, qps[a.device], qps[b.device].qpn, b.iface.local_gid, b.iface.mac)
  return qps

def rdma_mem(nic:str, pair:tuple[str, str], name:str, size:int, dtype:DType=dtypes.uint8) -> UOp:
  return UOp.extern((size,), dtype, nic, to_name(*pair, name))
def rdma_ring(nic:str, pair:tuple[str, str], is_recv:bool) -> UOp:
  return rdma_mem(nic, pair, "rq" if is_recv else "sq", RING_ENTRIES * (WQE_SIZE if is_recv else WQE_SIZE + 8))
def rdma_cq(nic:str, pair:tuple[str, str], is_recv:bool) -> UOp: return rdma_mem(nic, pair, "rcq" if is_recv else "scq", CQ_ENTRIES * 32)
def rdma_seq(nic:str, pair:tuple[str, str], is_recv:bool) -> UOp: return rdma_mem(nic, pair, "rq_seq" if is_recv else "sq_seq", 1, dtypes.uint64)
def rdma_psn(nic:str, pair:tuple[str, str]) -> UOp: return rdma_mem(nic, pair, "psn", 1, dtypes.uint64) # the next psn of the sends
def rdma_db(nic:str, pair:tuple[str, str]) -> UOp: return rdma_mem(nic, pair, "db", 1, dtypes.uint64)

@functools.cache
def rdma_kernel(gpu:str, is_recv:bool, qpn:int, cq_id:int) -> UOp:
  ring = UOp.param(1, dtypes.uint64, RING_ENTRIES * (WQE_SIZE + 8) // 8, gpu, volatile=True)
  cq, db = UOp.param(2, dtypes.uint16, CQ_ENTRIES * 16, gpu, volatile=True), UOp.param(5, dtypes.uint64, 1, gpu, volatile=True)
  seq, psn = UOp.param(3, dtypes.uint64, 1, gpu), UOp.param(4, dtypes.uint64, 1, gpu)
  va, key, size = (UOp.param(i, dtypes.uint64, addrspace=AddrSpace.ALU) for i in (6, 7, 8))

  r = UOp.range(ceildiv(size, RDMA_CHUNK), 0, dtype=dtypes.uint64)
  n, p, off = seq.after(r).index(0).load(), psn.after(r).index(0).load(), r * RDMA_CHUNK
  slot, nb = n % RING_ENTRIES, (size - off).minimum(RDMA_CHUNK)
  packets = ceildiv(nb, MTU)

  # a send also fills in its msn entry: the slot, the psn after it, its first psn
  wqe = (struct.unpack_from("<Q", (recv_wqe if is_recv else send_wqe)(0, 0, 0))[0], 0 if is_recv else nb, 0, 0, va + off, nb << 32 | key)
  msn = ring.index(RING_ENTRIES * WQE_SIZE // 8 + slot).store(slot << 48 | (p + packets & 0xffffff) << 24 | p & 0xffffff)
  posted = UOp.group(*[ring.index(slot * (WQE_SIZE // 8) + k).store(w) for k, w in enumerate(wqe)], None if is_recv else msn).barrier(arg="system")

  rung = db.after(posted).index(0).store(db_value(qpn, bnxt.DBC_DBC_TYPE_RQ if is_recv else bnxt.DBC_DBC_TYPE_SQ, (n + 1) % RING_ENTRIES,
                                                  (n + 1) // RING_ENTRIES & 1))
  cqe = cq.after(rung, loop:=UOp.loop(1)).index((n % CQ_ENTRIES) * 16 + 12).load()
  done = cqe.backedge(loop, cqe.ne((n // CQ_ENTRIES & 1 ^ 1 | (2 if is_recv else 0)).cast(dtypes.uint16))).barrier(arg="system")
  acked = db.after(done).index(0).store(db_value(cq_id, bnxt.DBC_DBC_TYPE_CQ, (n + 1) % CQ_ENTRIES, (n + 1) // CQ_ENTRIES & 1))
  bumped = UOp.group(seq.after(acked).index(0).store(n + 1), None if is_recv else psn.after(acked).index(0).store(p + packets))
  return bumped.end(r).sink(arg=KernelInfo("rdma_recv" if is_recv else "rdma_send", opts_to_apply=()))

def rdma_copy(buf:UOp, nic:RDMADevice, pair:tuple[str, str], is_recv:bool) -> UOp:
  qp = rdma_qp(pair)[nic.device]
  seq, gpu = rdma_seq(nic.device, pair, is_recv), to_tuple(buf.device)[0]
  return rdma_kernel(gpu, is_recv, qp.qpn, qp.rcq_id if is_recv else qp.scq_id).call(buf, rdma_ring(nic.device, pair, is_recv).bitcast(dtypes.uint64),
    rdma_cq(nic.device, pair, is_recv).bitcast(dtypes.uint16), seq, rdma_psn(nic.device, pair),
    rdma_db(nic.device, pair), buf.getaddr(gpu), buf.storage_base.getaddr(nic.device),
    UOp.const(buf.nbytes(), dtypes.uint64))
