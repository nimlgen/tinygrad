from __future__ import annotations
import ctypes, struct
from dataclasses import replace
from tinygrad.uop.ops import UOp, uopfunc
from tinygrad.dtype import dtypes
from tinygrad.device import Buffer, host_of
from tinygrad.helpers import ceildiv, flatten, hi32, lo32, round_up
from tinygrad.runtime.autogen import nvme, pci
from extra.rtnext.support.system import PCIDevState, mem_load, mem_store, wait_cond, cfg_read, cfg_write, host_paddrs

# **** drives

PCI_IDS = (0x15b7, (0x5030, 0x5050)) # vendor, devices
SQE, CQE, ENTRIES = 1 << nvme.NVME_NVM_IOSQES, 1 << nvme.NVME_NVM_IOCQES, 0x1000 >> nvme.NVME_NVM_IOSQES # a queue is one page

# **** state

class State(PCIDevState): # sq and cq: the pages of the queue to create
  _fields_ = [(name, ctypes.c_uint64) for name in ("admin_sq", "admin_cq", "ident", "admin_seq", "db_stride", "max_xfer", "lba_shift", "size",
    "sq", "cq")]

def state_for(host:str) -> UOp: return UOp.extern((ctypes.sizeof(State),), dtypes.uint8, host, "nvme_state")
def mmio_for(s:UOp) -> UOp: return (m:=UOp.extern((1 << 12,), dtypes.uint32, s.device, "nvme_mmio")).replace(arg=replace(m.arg, volatile=True))
def mem_for(s:UOp) -> UOp: return (m:=UOp.extern((0x3000 // 4,), dtypes.uint32, s.device, "nvme_mem")).replace(arg=replace(m.arg, volatile=True))

# host memory, a page each
ADMIN_SQ, ADMIN_CQ, IDENT = 0x0, 0x1000, 0x2000

# **** access

def RREG32(s:UOp, reg:int) -> tuple[UOp, UOp]: return mem_load(s, mmio_for(s), reg // 4)

def WREG32(s:UOp, reg:UOp|int, val:UOp|int) -> UOp: return mem_store(s, mmio_for(s), reg // 4, val)

def wait_reg(s:UOp, reg:int, mask:int, value:int, **kwargs) -> UOp: return wait_cond(s, lambda s: RREG32(s, reg), mask, value, **kwargs)

# **** boot

@uopfunc
def nvme_enable(s:UOp) -> UOp:
  s, cmd = cfg_read(s, pci.PCI_COMMAND, 2)
  s = s.after(cfg_write(s, pci.PCI_COMMAND, 2, cmd | pci.PCI_COMMAND_MEMORY | pci.PCI_COMMAND_MASTER))
  s, cap_lo = RREG32(s, nvme.NVME_REG_CAP)
  s, cap_hi = RREG32(s, nvme.NVME_REG_CAP + 4)
  s = s.after(s.cfield(State.db_stride).store(UOp.const(4, dtypes.uint64) << (cap_hi & 0xf).cast(dtypes.uint64)))
  timeout_ms = (cap_lo >> 24 & 0xff) * 500

  # The controller starts over, with the admin queues
  s = WREG32(s, nvme.NVME_REG_CC, 0)
  s = wait_reg(s, nvme.NVME_REG_CSTS, nvme.NVME_CSTS_RDY, 0, timeout_ms=timeout_ms, err="the controller is not disabled")
  s = WREG32(s, nvme.NVME_REG_AQA, (ENTRIES - 1) << 16 | (ENTRIES - 1))
  for reg, field in ((nvme.NVME_REG_ASQ, State.admin_sq), (nvme.NVME_REG_ACQ, State.admin_cq)):
    s = WREG32(WREG32(s, reg, lo32(s.cfield(field).load())), reg + 4, hi32(s.cfield(field).load()))
  s = WREG32(s, nvme.NVME_REG_CC, nvme.NVME_CC_IOCQES | nvme.NVME_CC_IOSQES | nvme.NVME_CC_CSS_NVM | nvme.NVME_CC_ENABLE)
  return wait_reg(s, nvme.NVME_REG_CSTS, nvme.NVME_CSTS_RDY, 1, timeout_ms=timeout_ms, err="the controller is not enabled").sink()

@uopfunc
def nvme_identify(s:UOp) -> UOp:
  # A read is at most prp1 and a 256 entry list
  s = admin_submit(s, nvme.nvme_admin_identify, 0, s.cfield(State.ident).load(), 1)
  s, mdts = mem_load(s, mem_for(s), (IDENT + 76) // 4)
  pages_log2 = (mdts >> 8 & 0xff).eq(0).where(8, (mdts >> 8 & 0xff).minimum(8))
  s = s.after(s.cfield(State.max_xfer).store(UOp.const(0x1000, dtypes.uint64) << pages_log2.cast(dtypes.uint64)))

  # The first namespace: the block size of its format, its size
  s = admin_submit(s, nvme.nvme_admin_identify, 1, s.cfield(State.ident).load(), 0)
  s, flbas = mem_load(s, mem_for(s), (IDENT + 24) // 4)
  s, lbaf = mem_load(s, mem_for(s), (IDENT + 128) // 4 + (flbas >> 16 & 0xf))
  s, blocks_lo = mem_load(s, mem_for(s), IDENT // 4)
  s, blocks_hi = mem_load(s, mem_for(s), IDENT // 4 + 1)
  lba_shift = (lbaf >> 16 & 0xff).cast(dtypes.uint64)
  s = s.after(s.cfield(State.lba_shift).store(lba_shift))
  s = s.after(s.cfield(State.size).store((blocks_lo.cast(dtypes.uint64) | blocks_hi.cast(dtypes.uint64) << 32) << lba_shift))
  return admin_submit(s, nvme.nvme_admin_set_features, 0, 0, nvme.NVME_FEAT_NUM_QUEUES, 0xfffe << 16 | 0xfffe).sink()

# **** admin

def admin_submit(s:UOp, opcode:int, nsid:int=0, prp1:UOp|int=0, cdw10:int=0, cdw11:int=0) -> UOp:
  seq = s.cfield(State.admin_seq).load()
  slot, tail, phase = seq % ENTRIES, (seq + 1) % ENTRIES, (seq // ENTRIES + 1 & 1) << 16
  sqe = (opcode | slot << 16, nsid, 0, 0, 0, 0, lo32(prp1), hi32(prp1), 0, 0, cdw10, cdw11, 0, 0, 0, 0)
  for i, word in enumerate(sqe): s = mem_store(s, mem_for(s), ADMIN_SQ // 4 + slot * (SQE // 4) + i, word)
  s = WREG32(s.after(s.barrier()), nvme.NVME_REG_DBS, tail)

  # The answer has the phase of this pass over the queue, and no status
  def dw3(s:UOp) -> tuple[UOp, UOp]: return mem_load(s, mem_for(s), (ADMIN_CQ + 12) // 4 + slot * (CQE // 4))
  s = wait_cond(s, dw3, 1 << 16, phase, err=f"no answer to admin command {opcode:#x}")
  s = wait_cond(s, dw3, 0xfffe0000, 0, timeout_ms=0, err=f"admin command {opcode:#x} failed")
  s = WREG32(s, nvme.NVME_REG_DBS + s.cfield(State.db_stride).load(), tail)
  return s.after(s.cfield(State.admin_seq).store(seq + 1))

# **** queues

@uopfunc
def nvme_create_queue(s:UOp, qid:int) -> UOp:
  s = admin_submit(s, nvme.nvme_admin_create_cq, 0, s.cfield(State.cq).load(), (ENTRIES - 1) << 16 | qid, 1)
  return admin_submit(s, nvme.nvme_admin_create_sq, 0, s.cfield(State.sq).load(), (ENTRIES - 1) << 16 | qid, qid << 16 | 1).sink()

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
