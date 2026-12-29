from __future__ import annotations
import ctypes, struct
from dataclasses import replace
from typing import Any
from tinygrad.uop.ops import UOp, uopfunc
from tinygrad.dtype import dtypes
from tinygrad.device import Buffer, Compiled, host_of
from tinygrad.helpers import ceildiv, flatten, hi32, lo32, round_up, to_name
from tinygrad.runtime.autogen import nvme, pci
from tinygrad.runtime.support.system import PCIDevState, mem_load, mem_store, wait_cond, cfg_read, cfg_write, host_paddrs

PCI_IDS = (0x15b7, (0x5030, 0x5050)) # vendor, devices
SQE, CQE, ENTRIES = 1 << nvme.NVME_NVM_IOSQES, 1 << nvme.NVME_NVM_IOCQES, 0x1000 >> nvme.NVME_NVM_IOSQES # a queue is one page

# **** state

class State(PCIDevState):
  _fields_ = [(name, ctypes.c_uint64) for name in ("cap", "admin_sq", "admin_cq", "admin_slot")]

def state_for(host:str) -> UOp: return UOp.extern((ctypes.sizeof(State),), dtypes.uint8, host, "nvme_state")
def mmio_for(s:UOp) -> UOp: return (m:=UOp.extern((1 << 12,), dtypes.uint32, s.device, "nvme_mmio")).replace(arg=replace(m.arg, volatile=True))
def cq_for(s:UOp) -> UOp: return (m:=UOp.extern((1 << 10,), dtypes.uint32, s.device, "nvme_admin_cq")).replace(arg=replace(m.arg, volatile=True))

# **** controller

@uopfunc
def nvme_enable(s:UOp) -> UOp:
  s, cmd = cfg_read(s, pci.PCI_COMMAND, 2)
  s = s.after(cfg_write(s, pci.PCI_COMMAND, 2, cmd | pci.PCI_COMMAND_MEMORY | pci.PCI_COMMAND_MASTER))
  s, cap_lo = mem_load(s, mmio_for(s), nvme.NVME_REG_CAP // 4)
  s, cap_hi = mem_load(s, mmio_for(s), nvme.NVME_REG_CAP // 4 + 1)
  s = s.after(s.cfield(State.cap).store(cap_lo.cast(dtypes.uint64) | cap_hi.cast(dtypes.uint64) << 32))
  def ready(s:UOp) -> tuple[UOp, UOp]: return mem_load(s, mmio_for(s), nvme.NVME_REG_CSTS // 4)
  timeout_ms = (cap_lo >> 24 & 0xff) * 500

  s = mem_store(s, mmio_for(s), nvme.NVME_REG_CC // 4, 0)
  s = wait_cond(s, ready, nvme.NVME_CSTS_RDY, 0, timeout_ms, "the controller is not disabled")
  s = mem_store(s, mmio_for(s), nvme.NVME_REG_AQA // 4, (ENTRIES - 1) << 16 | (ENTRIES - 1))
  for reg, field in ((nvme.NVME_REG_ASQ, State.admin_sq), (nvme.NVME_REG_ACQ, State.admin_cq)):
    s = mem_store(s, mmio_for(s), reg // 4, lo32(s.cfield(field).load()))
    s = mem_store(s, mmio_for(s), reg // 4 + 1, hi32(s.cfield(field).load()))
  s = mem_store(s, mmio_for(s), nvme.NVME_REG_CC // 4, nvme.NVME_CC_IOCQES | nvme.NVME_CC_IOSQES | nvme.NVME_CC_CSS_NVM | nvme.NVME_CC_ENABLE)
  return wait_cond(s, ready, nvme.NVME_CSTS_RDY, 1, timeout_ms, "the controller is not enabled").sink()

@uopfunc
def nvme_admin_submit(s:UOp) -> UOp: # python wrote the command of admin_slot
  slot, db_stride = s.cfield(State.admin_slot).load(), UOp.const(1, dtypes.uint64) << (s.cfield(State.cap).load() >> 32 & 0xf)
  tail, dw3 = (slot + 1) % ENTRIES, slot * 4 + 3
  def completed(s:UOp) -> tuple[UOp, UOp]:
    s, done = mem_load(s, cq_for(s), dw3)
    return s, done.ne(0)

  s = mem_store(s, cq_for(s), dw3, 0)
  s = mem_store(s.after(s.barrier()), mmio_for(s), nvme.NVME_REG_DBS // 4, tail)
  s = wait_cond(s, completed, err="no answer to an admin command")
  s = mem_store(s, mmio_for(s), nvme.NVME_REG_DBS // 4 + db_stride, tail)
  return s.after(s.cfield(State.admin_slot).store(tail)).sink()

def nvme_admin(iface:Any, opcode:int, nsid:int=0, prp1:int=0, cdw10:int=0, cdw11:int=0):
  slot = iface.state.admin_slot
  command = struct.pack("<IIQQQQII16x", opcode | (slot + 1) << 16, nsid, 0, 0, prp1, 0, cdw10, cdw11)
  iface.admin_sq.host[slot * SQE:(slot + 1) * SQE] = command
  iface.run(nvme_admin_submit)
  if status:=iface.admin_cq.host.view(slot * CQE + 12, 4, fmt='I')[0] >> 17:
    raise RuntimeError(f"nvme {iface.name}: command {opcode:#x} failed, status {status:#x}")

def nvme_init(iface:Any):
  iface.admin_sq, iface.admin_cq, ident = [Buffer(host_of(), 0x1000, initial_value=bytes(0x1000)) for _ in range(3)]
  iface.state.admin_sq, iface.state.admin_cq, ident_addr = [host_paddrs(buf._buf, 0x1000)[0] for buf in (iface.admin_sq, iface.admin_cq, ident)]
  Compiled.link_bufs[to_name(iface.host_dev, "nvme_admin_cq")] = iface.admin_cq
  iface.run(nvme_enable)

  nvme_admin(iface, nvme.nvme_admin_identify, 0, ident_addr, 1)
  iface.max_xfer = 0x1000 << min(ident.host[77] or 8, 8) # at most prp1 and a 256 entry list
  nvme_admin(iface, nvme.nvme_admin_identify, 1, ident_addr, 0)
  iface.lba_shift = ident.host[128 + 4 * (ident.host[26] & 0xf) + 2]
  iface.size = ident.host.view(0, 8, fmt='Q')[0] << iface.lba_shift
  nvme_admin(iface, nvme.nvme_admin_set_features, 0, 0, nvme.NVME_FEAT_NUM_QUEUES, 0xfffe << 16 | 0xfffe)

# **** queues

def nvme_create_queue(iface:Any, qid:int) -> dict[str, Buffer]:
  sq, cq, seq = [Buffer(host_of(), 0x1000, initial_value=bytes(0x1000)) for _ in range(3)]
  sq_addr, cq_addr = [host_paddrs(buf._buf, 0x1000)[0] for buf in (sq, cq)]
  nvme_admin(iface, nvme.nvme_admin_create_cq, 0, cq_addr, (ENTRIES - 1) << 16 | qid, 1)
  nvme_admin(iface, nvme.nvme_admin_create_sq, 0, sq_addr, (ENTRIES - 1) << 16 | qid, qid << 16 | 1)
  db_stride = 4 << (iface.state.cap >> 32 & 0xf)
  sq_db, cq_db = [iface.bars[0].view(4, nvme.NVME_REG_DBS + (2 * qid + i) * db_stride) for i in range(2)]
  return {"sq": sq, "cq": cq, "seq": seq.view(8, 0), "sq_db": sq_db, "cq_db": cq_db}

def nvme_prp_table(pages:list[int]) -> tuple[Buffer, int]: # each page and a pointer to the prp list of the pages after it, then the lists
  size = round_up(16 * len(pages), 0x1000)
  table = Buffer(host_of(), size + ceildiv(len(pages) + 1, 256) * 0x1000, preallocate=True)
  table_pages = host_paddrs(table._buf, table.nbytes)
  lists = table_pages[size // 0x1000:]
  for j in range(len(lists)):
    chunk = pages[256 * j:256 * j + 512] # list pages overlap, so a prp list never crosses a page and needs no chaining
    table.host.view(size + j * 0x1000, 8 * len(chunk))[:] = struct.pack(f"<{len(chunk)}Q", *chunk)
  entries = flatten((page, lists[(p + 1) // 256] + (p + 1) % 256 * 8) for p, page in enumerate(pages))
  table.host.view(0, 8 * len(entries))[:] = struct.pack(f"<{len(entries)}Q", *entries)
  return table, table_pages[0]
