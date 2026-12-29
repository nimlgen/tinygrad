from __future__ import annotations
import ctypes, functools, glob, os, pathlib
from tinygrad.device import Allocator, Buffer, BufferSpec, BufferStorage, Compiled, Device, HOST_DEVS, host_of
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import ceildiv, round_up, to_name, to_tuple
from tinygrad.runtime.autogen import nvme
from tinygrad.uop.ops import KernelInfo, Ops, PatternMatcher, UOp, UPat
from tinygrad.codegen.compile import compile_linear
from tinygrad.engine.realize import link_linear, run_linear
from extra.rtnext.support.system import pci_list, pci_open, host_paddrs, host_unmap, host_link, bus_addr, filter_visible_devices, flock_acquire
from extra.rtnext.drivers.nvme import ENTRIES, PCI_IDS, State, state_for, nvme_enable, nvme_identify, nvme_create_queue, nvme_prp_table

class PCIIface:
  def __init__(self, dev:NVMEDevice, dev_id:int):
    drives = filter_visible_devices(pci_list(*PCI_IDS), "NVME")
    self.count, (self.name, _) = len(drives), drives[dev_id]
    self.host_dev = Device.canonicalize(f"{host_of()}:{dev_id}")

    # make sure the drive isn't mounted or used by md/lvm
    mounted = {line.split()[0] for line in pathlib.Path("/proc/mounts").read_text().splitlines()}
    for b in [b for b in glob.glob("/sys/class/block/*") if f"/{self.name}/" in os.path.realpath(b)]:
      assert f"/dev/{os.path.basename(b)}" not in mounted and not os.listdir(f"{b}/holders"), f"{self.name} is in use by the system: {b}"

    flock_acquire(f"nvme_{self.name}.lock")
    state = Buffer(host_of(), sz:=ctypes.sizeof(State), initial_value=bytes(sz))
    self.state, self.mem = State.from_address(state.host.addr), Buffer(host_of(), 0x3000, initial_value=bytes(0x3000))
    self.bars = pci_open(self.name, self.state, 0)
    self.state.admin_sq, self.state.admin_cq, self.state.ident = host_paddrs(self.mem._buf, 0x3000)
    Compiled.link_bufs |= {to_name(self.host_dev, n): b for n, b in (("nvme_state", state), ("nvme_mmio", self.bars[0]), ("nvme_mem", self.mem))}

    # boot
    self.run(nvme_enable)
    self.run(nvme_identify)

  def run(self, fn, *args):
    run_linear(host_link(fn(state_for(self.host_dev), *args)), update_stats=False)
    err, self.state.err = self.state.err, 0
    if err: raise RuntimeError(f"nvme {self.name}: {self.state.err_msg.decode()}")

  def create_queue(self, qid:int) -> dict[str, Buffer]:
    sq, cq, seq = [Buffer(host_of(), 0x1000, initial_value=bytes(0x1000)) for _ in range(3)]
    self.state.sq, self.state.cq = [host_paddrs(buf._buf, 0x1000)[0] for buf in (sq, cq)]
    self.run(nvme_create_queue, qid)
    sq_db, cq_db = [self.bars[0].view(4, nvme.NVME_REG_DBS + (2 * qid + i) * self.state.db_stride) for i in range(2)]
    return {"sq": sq, "cq": cq, "seq": seq.view(8, 0), "sq_db": sq_db, "cq_db": cq_db}

class NVMEAllocator(Allocator['NVMEDevice']):
  lru = False
  def __init__(self, dev:NVMEDevice):
    super().__init__(dev)
    self.prp_tables = set[Buffer]()

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage: return BufferStorage(0)

  def _map(self, buf:Buffer) -> BufferStorage: # the prp table of its pages, at the address its device has it
    size, name, host_mem = round_up(buf.nbytes, 0x1000), buf.device.split(":")[0], list[tuple[int, int]]()
    if name in HOST_DEVS:
      pages = host_paddrs(buf._buf, size)
      host_mem.append((pages[0], size))
    else: # through the vram bar, also in a hive
      bars = Device[buf.device].iface.bars
      vram, paddr = (bars[0], buf.meta) if name == "AMD" else (bars[1], buf.meta.hMemory)
      pages = list(range(start:=bus_addr(vram) + paddr, start + size, 0x1000))

    table, table_paddr = nvme_prp_table(pages)
    host_mem.append((table_paddr, table.nbytes))
    self.prp_tables.add(table) # until _unmap: the gc can finalize a buffer that only the metadata of cached storage holds
    return BufferStorage(table.get_buf(buf.device), (table, host_mem))

  def _unmap(self, mapping:BufferStorage):
    table, host_mem = mapping.meta
    for paddr, size in host_mem: host_unmap(paddr, size)
    self.prp_tables.remove(table)
    table.deallocate()

  def _copyout(self, dest:memoryview, src:int): # the host runs the read, into memory of its own
    drive, host = self.dev.nvme, Buffer(host_of(), dest.nbytes, preallocate=True)
    assert (src | dest.nbytes) % (1 << drive.lba_shift) == 0, f"{self.dev.device} reads whole blocks, not {dest.nbytes} bytes at {src}"
    bufs = [host, *self.dev.queue("host").values(), host.get_storage(self.dev.device).meta[0]]
    lba0, nbytes = [UOp.const(x, dtypes.u64) for x in (src >> drive.lba_shift, dest.nbytes)]
    call = nvme_read(drive.max_xfer, drive.lba_shift, host_of()).call(*[UOp.from_buffer(b, dtypes.u8) for b in bufs], lba0, nbytes)
    run_linear(link_linear(compile_linear(UOp(Ops.LINEAR, src=(call,)), beam=0)), update_stats=False)
    dest[:] = host.host[:]

class NVMEDevice(Compiled):
  ifaces = [PCIIface]

  def __init__(self, device:str):
    self.iface = self._select_iface(device)
    self.nvme = self.iface.state
    self.queues = dict[str, dict[str, Buffer]]()
    super().__init__(device, NVMEAllocator(self), None, props={"max_xfer": self.nvme.max_xfer, "lba_shift": self.nvme.lba_shift})
    names = ("sq", "cq", "seq", "sq_db", "cq_db")
    Compiled.link_bufs |= {to_name(device, f"gpu{i}", n): lambda b, i=i, n=n: self.queue(f"gpu{i}")[n] for i in range(16) for n in names}
  def synchronize(self, timeout:int|None=None): pass

  def queue(self, name:str) -> dict[str, Buffer]: # one for each device that runs reads
    if name not in self.queues: self.queues[name] = self.iface.create_queue(len(self.queues) + 1)
    return self.queues[name]

# *****************
# UOps implementation

@functools.cache
def nvme_read(max_xfer:int, lba_shift:int, gpu:str) -> UOp:
  sq, cq = UOp.param(1, dtypes.u64, 0x1000 // 8, gpu, volatile=True), UOp.param(2, dtypes.u32, 0x1000 // 4, gpu, volatile=True)
  seq, prps = UOp.param(3, dtypes.u64, 1, gpu), UOp.param(6, dtypes.u64, 1 << 30, gpu)
  sq_db, cq_db = (UOp.param(i, dtypes.u32, 1, gpu, volatile=True) for i in (4, 5))
  lba0, nbytes = (UOp.param(i, dtypes.u64, addrspace=AddrSpace.ALU) for i in (7, 8))

  w = UOp.range(ceildiv(nbytes, (ENTRIES - 1) * max_xfer), 0, dtype=dtypes.u64)
  start, wave_off = seq.after(w).index(0).load(), w * ((ENTRIES - 1) * max_xfer)
  n = ceildiv(nbytes - wave_off, max_xfer).minimum(ENTRIES - 1)

  j = UOp.range(n, 1, dtype=dtypes.u64)
  slot, off = (start + j) % ENTRIES, wave_off + j * max_xfer
  nb, row = (nbytes - off).minimum(max_xfer), off // 0x1000 * 2
  prp2 = prps.index((row + 2 - (nb > 0x2000).cast(dtypes.u64)).valid(nb > 0x1000)).load()
  sqe = ((slot + 1) << 16 | nvme.nvme_cmd_read | 1 << 32, 0, 0, prps.index(row).load(), prp2, lba0 + (off >> lba_shift), (nb >> lba_shift) - 1, 0)
  filled = UOp.group(*[sq.index(slot * 8 + k).store(v) for k, v in enumerate(sqe)]).end(j)

  last, tail = (start + n - 1) % ENTRIES * 4 + 3, ((start + n) % ENTRIES).cast(dtypes.u32)
  rung = sq_db.after(cq.after(filled).index(last).store(0).barrier(arg="system")).index(0).store(tail)
  dw3 = cq.after(rung, loop:=UOp.loop(2)).index(last).load()
  acked = cq_db.after(dw3.backedge(loop, dw3.eq(0)).barrier(arg="system")).index(0).store(tail)
  return seq.after(acked.barrier(arg="system")).index(0).store(start + n).end(w).sink(arg=KernelInfo(f"nvme_read_{max_xfer}", opts_to_apply=()))

def nvme_copy(dst:UOp, src:UOp) -> UOp|None:
  if not (drive:=to_tuple(src.device)[0]).startswith("NVME"): return None
  gpu = to_tuple(dst.device)[0]
  slot = f"gpu{gpu.split(':')[1] if ':' in gpu else 0}"
  max_xfer, lba_shift = (t:=Device.target_for(drive)).get("max_xfer", 128 << 10), t.get("lba_shift", 9)
  (dbase, doff), soff = dst.buffer_view, src.buffer_view[1]
  assert doff % 0x1000 == 0 and (soff | src.nbytes()) % (1 << lba_shift) == 0, \
    f"{drive} reads whole blocks of {1 << lba_shift} bytes into page aligned memory, not {src.nbytes()} bytes at {soff} to {doff}"
  def mem(name:str, size:int, dtype) -> UOp: return UOp.extern((size,), dtype, drive, to_name(slot, name))
  prps, lba0 = dbase.getaddr(drive) + doff // 0x1000 * 16, src.getaddr(drive) >> lba_shift
  return nvme_read(max_xfer, lba_shift, gpu).call(dst, mem("sq", 0x1000 // 8, dtypes.u64), mem("cq", 0x1000 // 4, dtypes.u32),
    mem("seq", 1, dtypes.u64), mem("sq_db", 1, dtypes.u32), mem("cq_db", 1, dtypes.u32), prps, lba0, UOp.const(src.nbytes(), dtypes.u64))
Compiled.pm_prep = PatternMatcher([(UPat(Ops.STORE).call(UPat(name="dst"), UPat(name="src")), nvme_copy)]) + Compiled.pm_prep
