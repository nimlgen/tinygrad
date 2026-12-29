from __future__ import annotations
import ctypes, struct
from dataclasses import dataclass, replace
from typing import Any
from tinygrad.uop.ops import UOp, uopfunc
from tinygrad.dtype import dtypes
from tinygrad.device import Buffer, Compiled, host_of
from tinygrad.helpers import DEBUG, ceildiv, getenv, round_up, to_name, wait_cond
from tinygrad.runtime.autogen import bnxt, pci
from extra.rtnext.support.system import PCIDevState, mem_load, mem_store, cfg_read, cfg_write, pci_reset, host_paddrs

# **** nics

PCI_IDS = (0x14e4, (0x1760,)) # vendor, devices
BNXT_DEBUG = getenv("BNXT_DEBUG", 0)

# **** state

class State(PCIDevState):
  _fields_ = [("doorbell", ctypes.c_uint64), ("cmdq_prod", ctypes.c_uint32), ("req", ctypes.c_uint32 * (bnxt.HWRM_MAX_REQ_LEN // 4))]

def state_for(host:str) -> UOp: return UOp.extern((ctypes.sizeof(State),), dtypes.uint8, host, "bnxt_state")
def mmio_for(s:UOp) -> UOp: return (m:=UOp.extern((1 << 10,), dtypes.uint32, s.device, "bnxt_mmio")).replace(arg=replace(m.arg, volatile=True))
def db_for(s:UOp) -> UOp: return (m:=UOp.extern((1,), dtypes.uint64, s.device, "bnxt_db")).replace(arg=replace(m.arg, volatile=True))

# **** access

def WREG32(s:UOp, reg:int, val:UOp|int) -> UOp: return mem_store(s, mmio_for(s), reg // 4, val)

# **** boot and finalization

@uopfunc
def bnxt_reset(s:UOp) -> UOp:
  s, cmd = cfg_read(s.after(pci_reset(s)), pci.PCI_COMMAND, 2)
  return s.after(cfg_write(s, pci.PCI_COMMAND, 2, cmd | pci.PCI_COMMAND_MASTER)).sink()

def bnxt_init(iface:Any):
  iface.run(bnxt_reset)
  iface.hwrm_seq, iface.mem = 0, list[Buffer]()
  iface.resp, (iface.resp_addr,) = bnxt_alloc(iface, 0x1000)

  ver = hwrm(iface, "ver_get")
  if DEBUG >= 2: print(f"bnxt {iface.name}: firmware {ver.hwrm_fw_maj_8b}.{ver.hwrm_fw_min_8b}.{ver.hwrm_fw_bld_8b}")
  hwrm(iface, "func_reset", timeout_ms=40000)
  caps = hwrm(iface, "func_qcaps", fid=0xffff)
  iface.mac, iface.port_id = int.from_bytes(bytes(caps.mac_address), 'big'), caps.port_id
  hwrm(iface, "func_drv_rgtr")
  iface.doorbell = iface.bars[2].view(8, hwrm(iface, "func_qcfg", fid=0xffff).legacy_l2_db_size_kb * 1024)
  Compiled.link_bufs[to_name(iface.host_dev, "bnxt_db")] = iface.doorbell

  bnxt_init_backing_store(iface)
  rcfw_init(iface)
  bnxt_init_l2(iface)
  iface.local_gid = bytes(10) + b'\xff\xff\x0a' + iface.mac.to_bytes(6, 'big')[3:]
  gid, src_mac = struct.unpack(">4I", iface.local_gid)[::-1], struct.unpack(">3H", iface.mac.to_bytes(6, 'big'))
  iface.gid_id = rcfw(iface, "add_gid", gid=gid, src_mac=src_mac).xid

  if DEBUG >= 2: print(f"bnxt {iface.name}: booted mac={iface.mac.to_bytes(6, 'big').hex(':')} gid={iface.local_gid.hex()}")

def bnxt_fini(iface:Any): hwrm(iface, "func_drv_unrgtr")

BNXT_BACKING_STORE = ((0, 64), (1, 0), (2, 128), (3, 0), (4, 2), (5, 0), (6, 0), (14, 1024), (15, 0)) # type, entries above the minimum

def bnxt_init_backing_store(iface:Any):
  counts: dict[int, int] = {}
  for typ, extra in BNXT_BACKING_STORE:
    caps = hwrm(iface, "func_backing_store_qcaps_v2", type=typ)
    size, splits = caps.entry_size, tuple(getattr(caps, f"split_entry_{j}") for j in range(caps.subtype_valid_cnt))
    counts[typ] = n = counts[0] if typ == 15 else max(caps.min_num_entries, sum(splits) + extra)
    # a zero bitmap means the type has a single instance 0
    for instance in [i for i in range(8) if caps.instance_bit_map >> i & 1] or [0]:
      mem, paddrs = bnxt_alloc(iface, n * size)
      if caps.ctx_init_value:
        init = bytearray(mem.nbytes)
        init[caps.ctx_init_offset::size] = bytes([caps.ctx_init_value]) * len(range(caps.ctx_init_offset, mem.nbytes, size))
        mem.host[:] = init
      lvl, base = bnxt_alloc_pbl(iface, paddrs)
      hwrm(iface, "func_backing_store_cfg_v2", type=typ, instance=instance, entry_size=size, num_entries=n, page_dir=base,
        page_size_pbl_level=lvl, subtype_valid_cnt=len(splits),
        flags=bnxt.FUNC_BACKING_STORE_CFG_V2_REQ_FLAGS_BS_CFG_ALL_DONE if typ == 15 else 0,
        **{f"split_entry_{j}": v for j, v in enumerate(splits)})

# L2 receive path, required for RoCE ingress even though no ethernet receive buffers are posted
def bnxt_init_l2(iface:Any):
  cq = bnxt_alloc_queue(iface)
  ci = hwrm(iface, "ring_alloc", enables=bnxt.RING_ALLOC_REQ_ENABLES_NQ_RING_ID_VALID, ring_type=bnxt.RING_ALLOC_REQ_RING_TYPE_L2_CMPL,
    page_tbl_addr=cq.pbl_addr, page_size=12, page_tbl_depth=cq.pbl_level, length=16, nq_ring_id=iface.nq_id).ring_id
  rx = bnxt_alloc_queue(iface)
  ri = hwrm(iface, "ring_alloc", enables=bnxt.RING_ALLOC_REQ_ENABLES_NQ_RING_ID_VALID |
    bnxt.RING_ALLOC_REQ_ENABLES_RX_BUF_SIZE_VALID, ring_type=bnxt.RING_ALLOC_REQ_RING_TYPE_RX, page_tbl_addr=rx.pbl_addr,
    page_size=12, page_tbl_depth=rx.pbl_level, length=16, rx_buf_size=640, nq_ring_id=iface.nq_id).ring_id
  vi = hwrm(iface, "vnic_alloc").vnic_id
  hwrm(iface, "vnic_cfg", enables=bnxt.VNIC_CFG_REQ_ENABLES_MRU | bnxt.VNIC_CFG_REQ_ENABLES_DEFAULT_RX_RING_ID |
    bnxt.VNIC_CFG_REQ_ENABLES_DEFAULT_CMPL_RING_ID, vnic_id=vi, mru=9018, default_rx_ring_id=ri, default_cmpl_ring_id=ci)
  hwrm(iface, "cfa_l2_filter_alloc", flags=bnxt.CFA_L2_FILTER_ALLOC_REQ_FLAGS_PATH_RX,
    enables=bnxt.CFA_L2_FILTER_ALLOC_REQ_ENABLES_L2_ADDR | bnxt.CFA_L2_FILTER_ALLOC_REQ_ENABLES_L2_ADDR_MASK |
    bnxt.CFA_L2_FILTER_ALLOC_REQ_ENABLES_DST_ID, l2_addr=tuple(iface.mac.to_bytes(6, 'big')), l2_addr_mask=(0xff,) * 6, dst_id=vi)

# **** memory

def bnxt_alloc(iface:Any, size:int) -> tuple[Buffer, list[int]]: # never freed
  iface.mem.append(buf:=Buffer(host_of(), size:=round_up(size, 0x1000), initial_value=bytes(size)))
  return buf, host_paddrs(buf._buf, size)

def bnxt_alloc_pbl(iface:Any, paddrs:list[int], queue=False) -> tuple[int, int]:
  if len(paddrs) == 1: return 0, paddrs[0]
  values = [p | bnxt.PTU_PTE_VALID for p in paddrs]
  if queue: values[-1], values[-2] = values[-1] | bnxt.PTU_PTE_LAST, values[-2] | bnxt.PTU_PTE_NEXT_TO_LAST
  table, table_paddrs = bnxt_alloc(iface, len(values) * 8)
  table.host[:len(values) * 8] = struct.pack(f"<{len(values)}Q", *values)
  if len(table_paddrs) == 1: return 1, table_paddrs[0]
  assert len(table_paddrs) <= 512, f"a pbl has two levels: {len(values)} pages need bigger pages"
  top, top_paddrs = bnxt_alloc(iface, 0x1000)
  top.host[:len(table_paddrs) * 8] = struct.pack(f"<{len(table_paddrs)}Q", *(p | bnxt.PTU_PTE_VALID for p in table_paddrs))
  return 2, top_paddrs[0]

@dataclass
class BNXTQueue:
  ring:Buffer; stride:int; pbl_level:int; pbl_addr:int; size:int=0x1000; write_idx:int=0; read_idx:int=0 # noqa: E702
  def read(self, i:int) -> bytes: return bytes(self.ring.host[(off:=i % (self.size // self.stride) * self.stride):off + self.stride])
  def write(self, i:int, data:bytes, aux=False): # aux: the msn table after the ring
    off = self.size + i % (self.size // self.stride) * 8 if aux else i % (self.size // self.stride) * self.stride
    self.ring.host[off:off + len(data)] = data

def bnxt_alloc_queue(iface:Any, stride:int=16, aux=False, entries:int=0) -> BNXTQueue: # a page of entries by default
  entries = entries or 0x1000 // stride
  ring, paddrs = bnxt_alloc(iface, (size:=entries * stride) + aux * entries * 8)
  return BNXTQueue(ring, stride, *bnxt_alloc_pbl(iface, paddrs, queue=True), size=size)

# a memory region over pages: the key addresses [va, va + size) as those pages
def bnxt_register_mem(iface:Any, paddrs:list[int], size:int, log_page_size:int=12, va:int|None=None) -> int:
  level, base = bnxt_alloc_pbl(iface, paddrs[:ceildiv(size, 1 << log_page_size)])
  return rcfw(iface, "register_mr", flags=bnxt.CMDQ_REGISTER_MR_FLAGS_ALLOC_MR,
    log2_pg_size_lvl=level << bnxt.CMDQ_REGISTER_MR_LVL_SFT | log_page_size << bnxt.CMDQ_REGISTER_MR_LOG2_PG_SIZE_SFT,
    access=bnxt.CMDQ_REGISTER_MR_ACCESS_LOCAL_WRITE | bnxt.CMDQ_REGISTER_MR_ACCESS_REMOTE_WRITE,
    log2_pbl_pg_size=12, pbl=base, va=paddrs[0] if va is None else va, mr_size=size).xid
def bnxt_unregister_mem(iface:Any, key:int): rcfw(iface, "deregister_mr", lkey=key)

# **** hwrm

BNXT_CHIMP_COMM, BNXT_CHIMP_COMM_TRIGGER = 0x0, 0x100

def send_req(s:UOp, off:int, size:int) -> UOp: # python wrote the request
  s = s.after(s.barrier())
  for i in range(size // 4):
    s, word = mem_load(s, s.bitcast(dtypes.uint32), State.req.offset // 4 + i)
    s = WREG32(s, off + i * 4, word)
  return s

@uopfunc
def hwrm_send(s:UOp) -> UOp:
  return WREG32(send_req(s, BNXT_CHIMP_COMM, bnxt.HWRM_MAX_REQ_LEN), BNXT_CHIMP_COMM_TRIGGER, 1).sink()

def hwrm(iface:Any, name:str, timeout_ms:int=10000, **fields) -> Any:
  inp, out = getattr(bnxt, f"struct_hwrm_{name}_input"), getattr(bnxt, f"struct_hwrm_{name}_output")
  iface.hwrm_seq = (iface.hwrm_seq + 1) & 0xffff
  data = bytes(inp(req_type=getattr(bnxt, f"HWRM_{name.upper()}"), cmpl_ring=bnxt.BNXT_HWRM_NO_CMPL_RING,
                   seq_id=iface.hwrm_seq, target_id=bnxt.BNXT_HWRM_TARGET, resp_addr=iface.resp_addr, **fields))
  iface.state.req[:] = memoryview(data.ljust(bnxt.HWRM_MAX_REQ_LEN, b'\0')).cast('I').tolist()
  resp, hdr = iface.resp.host, iface.resp.host.view(0, 8, fmt='H') # error, type, seq, length
  resp[:] = bytes(len(resp))
  iface.run(hwrm_send)
  wait_cond(lambda: (n := hdr[3]) and hdr[2] == iface.hwrm_seq and resp[n - 1], timeout_ms=timeout_ms, msg=f"HWRM {name}")
  ret = out.from_buffer_copy(resp[:ctypes.sizeof(out)])
  assert ret.error_code == 0, f"HWRM {name}: {ret.error_code}"
  return ret

# **** doorbells

def db_value(xid, typ, index, epoch):
  return (xid & bnxt.DBC_DBC_XID_MASK | bnxt.DBC_DBC_PATH_ROCE | typ | bnxt.BNXT_QPLIB_DBR_VALID) << 32 | \
         index & bnxt.DBC_DBC_INDEX_MASK | epoch << bnxt.BNXT_QPLIB_DBR_EPOCH_SHIFT

@uopfunc
def db_ring(s:UOp) -> UOp:
  s = s.after(s.barrier())
  return s.after(db_for(s).after(s).index(0).store(s.cfield(State.doorbell).load())).sink()

def bnxt_doorbell(iface:Any, xid:int, typ:int, index:int, epoch:int):
  iface.state.doorbell = db_value(xid, typ, index, epoch)
  iface.run(db_ring)

# **** rcfw

@uopfunc
def rcfw_open_cmdq(s:UOp) -> UOp: return send_req(s, bnxt.RCFW_COMM_BASE_OFFSET, ctypes.sizeof(bnxt.struct_cmdq_init)).sink()

@uopfunc
def rcfw_kick(s:UOp) -> UOp:
  s = WREG32(s.after(s.barrier()), bnxt.RCFW_COMM_BASE_OFFSET + bnxt.RCFW_PF_VF_COMM_PROD_OFFSET, s.cfield(State.cmdq_prod).load())
  return WREG32(s, bnxt.RCFW_COMM_BASE_OFFSET + bnxt.RCFW_COMM_TRIG_OFFSET, bnxt.RCFW_CMDQ_TRIG_VAL).sink()

def rcfw_init(iface:Any):
  iface.creq, iface.cmdq = bnxt_alloc_queue(iface), bnxt_alloc_queue(iface)
  iface.creq_id = hwrm(iface, "ring_alloc", ring_type=bnxt.RING_ALLOC_REQ_RING_TYPE_NQ, page_tbl_addr=iface.creq.pbl_addr,
    page_size=12, page_tbl_depth=iface.creq.pbl_level, length=256, int_mode=bnxt.RING_ALLOC_REQ_INT_MODE_MSIX).ring_id

  bnxt_doorbell(iface, iface.creq_id, bnxt.DBC_DBC_TYPE_NQ_ARM, 0, 0)
  init = bnxt.struct_cmdq_init(cmdq_pbl=iface.cmdq.pbl_addr, creq_ring_id=iface.creq_id, cmdq_size_cmdq_lvl=256 << bnxt.CMDQ_INIT_CMDQ_SIZE_SFT)
  iface.state.req[:4] = memoryview(bytes(init)).cast('I').tolist()
  iface.run(rcfw_open_cmdq)

  _, (stats,) = bnxt_alloc(iface, 0x1000)
  rcfw(iface, "initialize_fw", stat_ctx_id=hwrm(iface, "stat_ctx_alloc", stats_dma_addr=stats, stats_dma_length=176).stat_ctx_id,
    flags=bnxt.CMDQ_INITIALIZE_FW_FLAGS_HW_REQUESTER_RETX_SUPPORTED)

  # RoCE notification ring: never armed or serviced, but CQ and L2 ring allocation require one
  nq = bnxt_alloc_queue(iface)
  iface.nq_id = hwrm(iface, "ring_alloc", ring_type=bnxt.RING_ALLOC_REQ_RING_TYPE_NQ, page_tbl_addr=nq.pbl_addr,
    page_size=12, page_tbl_depth=nq.pbl_level, length=16, logical_id=1, int_mode=bnxt.RING_ALLOC_REQ_INT_MODE_MSIX).ring_id

def rcfw(iface:Any, name:str, timeout_ms:int=20000, **fields) -> Any:
  req_t, resp_t = getattr(bnxt, f"struct_cmdq_{name}"), getattr(bnxt, f"struct_creq_{name}_resp")
  data = bytes(req_t(opcode=getattr(bnxt, f"CMDQ_BASE_OPCODE_{name.upper()}"),
                     cmd_size=(slots := ceildiv(ctypes.sizeof(req_t), 16)), **fields)).ljust(slots * 16, b'\0')
  cmdq, creq = iface.cmdq, iface.creq
  for i in range(slots): cmdq.write(cmdq.write_idx + i, data[i * 16:(i + 1) * 16])

  first, cmdq.write_idx = cmdq.write_idx == 0, cmdq.write_idx + slots
  iface.state.cmdq_prod = cmdq.write_idx & 0xffff | first << bnxt.FIRMWARE_FIRST_FLAG
  iface.run(rcfw_kick)

  while True: # skip async events (qp/cq error notifications)
    wait_cond(lambda: (creq.read(creq.read_idx)[8] & bnxt.CREQ_BASE_V) != (creq.read_idx // 256 & 1), timeout_ms=timeout_ms, msg=f"RCFW {name}")

    ret = resp_t.from_buffer_copy(creq.read(creq.read_idx))
    creq.read_idx += 1

    # NQ_ARM also publishes the CREQ consumer index, which is what frees ring space for the next command
    bnxt_doorbell(iface, iface.creq_id, bnxt.DBC_DBC_TYPE_NQ_ARM, creq.read_idx & 255, (creq.read_idx // 256) & 1)
    if ret.type == bnxt.CREQ_BASE_TYPE_QP_EVENT and ret.event < bnxt.CREQ_QP_EVENT_EVENT_QP_ERROR_NOTIFICATION: break
  assert ret.status == 0, f"RCFW {name}: {ret.status}"

  if BNXT_DEBUG >= 1: print(f"bnxt {iface.name}: rcfw {name} xid={getattr(ret, 'xid', 0):#x}")
  return ret

# **** queue pairs

BNXT_ACCESS, BNXT_INIT_MASK, BNXT_RTR_MASK, BNXT_RTS_MASK = 3, 0xd, 0x41515ad, 0xae005
WQE_SIZE, RING_ENTRIES, CQ_ENTRIES, MTU = 128, 4096, 4096, 4096

# a wqe: type, flags, size in 16 byte units, then the send header (length at dword 1) or the receive header, then the sge (va, key, size)
def send_wqe(va:int, key:int, size:int) -> bytes: return struct.pack("<BBB5xI20xQII", 0, bnxt.SQ_SEND_FLAGS_SIGNAL_COMP, 3, size, va, key, size)
def recv_wqe(va:int, key:int, size:int) -> bytes: return struct.pack("<BBB29xQII", 0x80, 0, 3, va, key, size)
def msn_entry(wqe_idx:int, psn:int, size:int) -> tuple[int, int]: # the entry and the psn after this send
  psn &= 0xffffff
  nxt = (psn + max(1, ceildiv(size, MTU))) & 0xffffff
  # Thor2 static-mode retransmission indexes WQEs, not 16B slots.
  return (wqe_idx % RING_ENTRIES) << bnxt.SQ_MSN_SEARCH_START_IDX_SFT | nxt << bnxt.SQ_MSN_SEARCH_NEXT_PSN_SFT | psn, nxt
def cqe_ready(cqe:bytes, cons:int) -> bool: return (cqe[24] & bnxt.CQ_BASE_TOGGLE) != (cons // CQ_ENTRIES & 1)

@dataclass
class BNXTQP: qpn:int; sq:BNXTQueue; rq:BNXTQueue; scq:BNXTQueue; rcq:BNXTQueue; scq_id:int; rcq_id:int; sq_psn:int=0 # noqa: E702

def qp_create(iface:Any) -> BNXTQP:
  scq, rcq = (bnxt_alloc_queue(iface, ctypes.sizeof(bnxt.struct_cq_base), entries=CQ_ENTRIES) for _ in range(2))
  scq_id, rcq_id = (rcfw(iface, "create_cq", cq_size=CQ_ENTRIES, pbl=q.pbl_addr, pg_size_lvl=q.pbl_level, cq_fco_cnq_id=iface.nq_id).xid
                    for q in (scq, rcq))
  sq, rq = bnxt_alloc_queue(iface, WQE_SIZE, aux=True, entries=RING_ENTRIES), bnxt_alloc_queue(iface, WQE_SIZE, entries=RING_ENTRIES)
  qpn = rcfw(iface, "create_qp", type=bnxt.CMDQ_CREATE_QP_TYPE_RC, scq_cid=scq_id, rcq_cid=rcq_id,
    sq_size=RING_ENTRIES, sq_fwo_sq_sge=6, sq_pbl=sq.pbl_addr, sq_pg_size_sq_lvl=sq.pbl_level,
    rq_size=RING_ENTRIES, rq_fwo_rq_sge=6, rq_pbl=rq.pbl_addr, rq_pg_size_rq_lvl=rq.pbl_level).xid
  qp_modify(iface, qpn, 1, BNXT_INIT_MASK, access=BNXT_ACCESS, pkey=0xffff)
  return BNXTQP(qpn, sq, rq, scq, rcq, scq_id, rcq_id)

def qp_modify(iface:Any, qpn:int, state:int, mask:int, network_type=0, **fields):
  rcfw(iface, "modify_qp", qp_cid=qpn, modify_mask=mask, network_type_en_sqd_async_notify_new_state=state | network_type, **fields)

def qp_connect(iface:Any, qp:BNXTQP, qpn:int, gid:bytes, mac:int): # to the qp of another nic
  network_type = bnxt.CMDQ_MODIFY_QP_NETWORK_TYPE_ROCEV2_IPV4
  dgid, dmac = struct.unpack("<4I", gid), struct.unpack("<3H", mac.to_bytes(6, 'big'))

  qp_modify(iface, qp.qpn, 2, BNXT_RTR_MASK, network_type=network_type, qp_type=bnxt.CMDQ_MODIFY_QP_QP_TYPE_RC, access=BNXT_ACCESS,
    pkey=0xffff, dgid=dgid, sgid_index=iface.gid_id, hop_limit=64, dest_mac=dmac, min_rnr_timer=1,
    path_mtu_pingpong_push_enable=bnxt.CMDQ_MODIFY_QP_PATH_MTU_MTU_4096, max_dest_rd_atomic=4, dest_qp_id=qpn)
  # a send to a not yet posted receive is retried forever
  qp_modify(iface, qp.qpn, 3, BNXT_RTS_MASK, network_type=network_type, qp_type=bnxt.CMDQ_MODIFY_QP_QP_TYPE_RC, access=BNXT_ACCESS,
    max_rd_atomic=1, rnr_retry=7, retry_cnt=7, timeout=14)

  if BNXT_DEBUG >= 1: print(f"bnxt: QP {qp.qpn:#x} connected (remote={qpn:#x})")

def qp_poll(iface:Any, cq:BNXTQueue, cq_id:int, timeout_ms=20000) -> bytes:
  wait_cond(lambda: cqe_ready(cq.read(cq.read_idx), cq.read_idx), timeout_ms=timeout_ms, msg="BNXT CQ")
  raw = cq.read(cq.read_idx)
  cq.read_idx += 1
  bnxt_doorbell(iface, cq_id, bnxt.DBC_DBC_TYPE_CQ, cq.read_idx % CQ_ENTRIES, (cq.read_idx // CQ_ENTRIES) & 1)
  assert raw[25] == 0, f"BNXT CQE status {raw[25]}"
  return raw

def qp_post_send(iface:Any, qp:BNXTQP, va:int, key:int, size:int):
  qp.sq.write(qp.sq.write_idx, send_wqe(va, key, size))
  entry, qp.sq_psn = msn_entry(qp.sq.write_idx, qp.sq_psn, size)
  qp.sq.write(qp.sq.write_idx, struct.pack("<Q", entry), aux=True)
  qp.sq.write_idx += 1
  bnxt_doorbell(iface, qp.qpn, bnxt.DBC_DBC_TYPE_SQ, qp.sq.write_idx % RING_ENTRIES, (qp.sq.write_idx // RING_ENTRIES) & 1)

def qp_post_recv(iface:Any, qp:BNXTQP, va:int, key:int, size:int):
  qp.rq.write(qp.rq.write_idx, recv_wqe(va, key, size))
  qp.rq.write_idx += 1
  bnxt_doorbell(iface, qp.qpn, bnxt.DBC_DBC_TYPE_RQ, qp.rq.write_idx % RING_ENTRIES, (qp.rq.write_idx // RING_ENTRIES) & 1)
