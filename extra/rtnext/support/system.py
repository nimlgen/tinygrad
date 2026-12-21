from __future__ import annotations
import os, mmap, array
from dataclasses import dataclass
from tinygrad.device import Buffer, BufferSpec, Compiled
from tinygrad.dtype import dtypes
from tinygrad.helpers import to_function_name
from tinygrad.uop.ops import UOp
from tinygrad.runtime.autogen import libc

# *** a pci device as its host sees it: what a driver's programs are written against

@dataclass(frozen=True)
class PCIDev:
  name: str
  device: int # what it is
  revision: int
  cfg: UOp # the fd of its config space
  bars: dict[int, UOp] # its memory

def pci_list(vendor:int, devices:tuple[int, ...]) -> list[str]: # the devices of this machine: bus and devfn, then vendor and device
  rows = [line.split() for line in open("/proc/bus/pci/devices").read().splitlines()]
  found = [int(row[0], 16) for row in rows if int(row[1][:4], 16) == vendor and int(row[1][4:], 16) in devices]
  return [f"0000:{x >> 8:02x}:{(x >> 3) & 0x1f:02x}.{x & 7}" for x in found]

def pci_open(pcibus:str, host:str="CPU") -> PCIDev: # sysfs gives a device to its user: no driver on it, no functions next to it, enabled, bars mapped
  sysfs, name = f"/sys/bus/pci/devices/{pcibus}", to_function_name(pcibus)
  for path, value in [("driver/unbind", pcibus), *[(f"../{pcibus[:-1]}{fn}/remove", "1") for fn in range(1, 8)], ("enable", "1")]:
    if os.path.exists(f"{sysfs}/{path}"): open(f"{sysfs}/{path}", "w").write(value)
  open("/proc/sys/vm/compact_unevictable_allowed", "w").write("0") # the locked pages it is given stay where they are

  # the config space is a file, a program reads and writes it by its fd
  cfg = UOp.extern((), dtypes.int32, host, f"{name}_cfg")
  Compiled.link_bufs[cfg.arg.name] = os.open(f"{sysfs}/config", os.O_RDWR | os.O_SYNC)

  # a bar is memory: start, end and flags of each are a row of resource
  rows = [[int(x, 16) for x in line.split()] for line in open(f"{sysfs}/resource").read().splitlines()[:6]]
  sizes = {i: end - start + 1 for i, (start, end, flags) in enumerate(rows) if flags & 0x200} # memory, not io ports
  bars = {i: UOp.extern((size,), dtypes.uint8, host, f"{name}_bar{i}") for i, size in sizes.items()}
  for i, size in sizes.items():
    addr = libc.mmap(0, size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, os.open(f"{sysfs}/resource{i}", os.O_RDWR | os.O_SYNC), 0)
    Compiled.link_bufs[bars[i].arg.name] = Buffer(host, size, options=BufferSpec(external_ptr=addr, nolru=True), preallocate=True)
  device, revision = (int(open(f"{sysfs}/{x}").read(), 16) for x in ("device", "revision"))
  return PCIDev(pcibus, device, revision, cfg, bars)

def host_paddrs(vaddr:int, size:int) -> list[int]: # where the pages of this machine's memory are, from now on
  if libc.mlock(vaddr, size): raise RuntimeError(f"Failed to lock memory at {vaddr:#x} with size {size:#x}")
  with open("/proc/self/pagemap", "rb") as pagemap:
    pagemap.seek(vaddr // 0x1000 * 8)
    return [(x & ((1 << 55) - 1)) * 0x1000 for x in array.array('Q', pagemap.read(size // 0x1000 * 8))]
