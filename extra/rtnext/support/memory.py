from __future__ import annotations
import array, collections
from dataclasses import dataclass, field
from typing import Callable
from tinygrad.runtime.support.memory import TLSFAllocator, MMIOInterface

# *** the address space of a gpu: its page tables are in the memory of the gpu, python writes them there

@dataclass(frozen=True)
class VM:
  mem: MMIOInterface # the memory of the gpu
  phys: TLSFAllocator # what is free of it
  va: TLSFAllocator # what is free of the addresses
  root: int # the top page table
  shifts: tuple[int, ...] # the bits of an address an entry of a level covers
  pte: Callable[..., int] # an entry, as the gpu reads it
  pte_table: Callable[[int, int], int|None] # the table an entry points to, None when it is a page
  used: dict[int, int] = field(default_factory=lambda: collections.defaultdict(int)) # the entries of a table: reading it back from the gpu is slow

def vm_map_pt(vm:VM, pt:int, lv:int, va:int, paddr:int, size:int, **flags):
  covers, entries = 1 << vm.shifts[lv], vm.mem.view(pt, 0x1000, fmt='Q')
  while size > 0:
    i = (va - vm.va.base) // covers % 512
    if size < covers or va % covers:
      # An entry does not fit here: the table below maps it
      if not entries[i]:
        vm.mem.view(below:=vm.phys.alloc(0x1000, 0x1000), 0x1000)[:] = bytes(0x1000)
        entries[i], vm.used[pt] = vm.pte(lv, below, table=True), vm.used[pt] + 1
      n = min(size, covers - va % covers)
      vm_map_pt(vm, vm.pte_table(lv, entries[i]), lv + 1, va, paddr, n, **flags)
    else:
      # Pages of this level, one after another. They are aligned as the least aligned of their start and their size
      n = min(size // covers, 512 - i) * covers
      first = vm.pte(lv, paddr, align=min(va & -va, n & -n), **flags)
      entries[i:i + n // covers] = array.array('Q', [first + off for off in range(0, n, covers)])
      vm.used[pt] += n // covers
    va, paddr, size = va + n, paddr + n, size - n

def vm_map(vm:VM, va:int, paddrs:list[tuple[int, int]], **flags): # segments of memory, one after another from va. flags are what pte takes
  for paddr, size in paddrs:
    vm_map_pt(vm, vm.root, 0, va, paddr, size, **flags)
    va += size

def vm_unmap(vm:VM, pt:int, lv:int, va:int, size:int): # the gpu has to forget what it knew of these addresses: its tlb is flushed after
  covers, entries = 1 << vm.shifts[lv], vm.mem.view(pt, 0x1000, fmt='Q')
  while size > 0:
    i, n = (va - vm.va.base) // covers % 512, min(size, covers - va % covers)
    assert entries[i], f"{va:#x} is not mapped"
    if (below:=vm.pte_table(lv, entries[i])) is None: entries[i], vm.used[pt] = 0, vm.used[pt] - 1
    else:
      # The table below: it is freed once it maps nothing
      vm_unmap(vm, below, lv + 1, va, n)
      if not vm.used[below]:
        vm.phys.free(below)
        del vm.used[below]
        entries[i], vm.used[pt] = 0, vm.used[pt] - 1
    va, size = va + n, size - n

def vm_alloc(vm:VM, size:int, contiguous=False, **flags) -> tuple[int, list[tuple[int, int]]]: # memory of the gpu at a new address
  paddrs:list[tuple[int, int]] = [(vm.phys.alloc(size, 0x1000), size)] if contiguous else []
  order = vm.shifts[0]
  while (left:=size - sum(psize for _, psize in paddrs)) > 0:
    # The longest segment that fits, to reduce TLB pressure
    order = min(order, left.bit_length() - 1)
    try: paddrs.append((vm.phys.alloc(1 << order, (2 << 20) if order >= 21 else 0x1000), 1 << order))
    except MemoryError:
      if order > 12: order -= 1
      else:
        for paddr, _ in paddrs: vm.phys.free(paddr)
        raise
  vm_map(vm, va:=vm.va.alloc(size, max(1 << (size.bit_length() - 1), 0x1000)), paddrs, **flags)
  return va, paddrs

def vm_free(vm:VM, va:int, paddrs:list[tuple[int, int]]):
  vm_unmap(vm, vm.root, 0, va, sum(size for _, size in paddrs))
  vm.va.free(va)
  for paddr, _ in paddrs: vm.phys.free(paddr)
