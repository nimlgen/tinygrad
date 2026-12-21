from __future__ import annotations
import functools
from typing import cast
from tinygrad.helpers import getenv, DEBUG, to_name
from tinygrad.device import Buffer, BufferSpec, Compiled
from tinygrad.runtime.autogen.am import am
from tinygrad.runtime.support.amd import AMDReg, import_asic_regs, import_soc
from tinygrad.runtime.support.memory import TLSFAllocator
from tinygrad.uop.ops import UOp
from tinygrad.dtype import dtypes
from extra.rtnext.support.system import PCIDev
from extra.rtnext.support.memory import VM
from extra.rtnext.am.ip import AMDev, FAULT, RESET, am_run, ih_interrupt_handler, psp_tmr_init, gmc_pte, gmc_pte_table, gmc_flush_tlb
from extra.rtnext.am.ip import gmc_init_sw, ih_init_sw, psp_init_sw, smu_init_sw, sdma_init_sw, gfx_init_sw, am_init_hw, am_fini_hw, am_recover_hw

# The gpus am boots, by pci device and revision. A row is what the discovery table of the gpu says: the version of its ip blocks,
# the register bases of every instance of them, its compute units, shader engines, lds size and the scratch slots of a compute unit
CHIPS = {
  (0x744c, 0xc8): dict( # 7900 XTX
    ip_ver={am.GC_HWIP: (11,0,0), am.SDMA0_HWIP: (6,0,0), am.SDMA1_HWIP: (6,0,0), am.HDP_HWIP: (6,0,0), am.MMHUB_HWIP: (3,0,0),
            am.OSSSYS_HWIP: (6,0,0), am.NBIO_HWIP: (4,3,0), am.MP0_HWIP: (13,0,0), am.MP1_HWIP: (13,0,0)},
    regs_offset={am.GC_HWIP: {0: (0x1260, 0xa000, 0x1c000, 0x2402c00)}, am.SDMA0_HWIP: {0: (0x1260, 0xa000, 0x1c000, 0x2402c00)},
                 am.SDMA1_HWIP: {0: (0x1260, 0xa000, 0x1c000, 0x2402c00)}, am.HDP_HWIP: {0: (0xf20, 0x240a400)},
                 am.MMHUB_HWIP: {0: (0x1a000, 0x2408800)}, am.OSSSYS_HWIP: {0: (0x10a0, 0x240a000)},
                 am.NBIO_HWIP: {0: (0x0, 0x14, 0xd20, 0x10400, 0x241b000, 0x4040000)},
                 am.MP0_HWIP: {0: (0x16000, 0xdc0000, 0xe00000, 0xe40000, 0x243fc00)},
                 am.MP1_HWIP: {0: (0x16000, 0xdc0000, 0xe00000, 0xe40000, 0x243fc00)}},
    cus=96, ses=6, lds=64, scratch_slots=32),
}

VA = TLSFAllocator(1 << 44, base=0x200000000000) # one address space for every gpu

def am_init_sw(pci_dev:PCIDev) -> AMDev:
  # The state the programs and python share
  host = pci_dev.bars[0].device
  st = UOp.extern((6,), dtypes.uint64, host, to_name("am_state", pci_dev.name))
  state = Compiled.link_bufs[st.arg.name] = Buffer(host, 6 * 8, options=BufferSpec(nolru=True), initial_value=bytes(6 * 8))

  # The device: what python has of its bars, and its row
  vram, doorbell, mmio = (cast(Buffer, Compiled.link_bufs[pci_dev.bars[i].arg.name]).host for i in (0, 2, 5))
  chip = CHIPS[(pci_dev.device, pci_dev.revision)]
  adev = AMDev(pci_dev, st, state.host.view(fmt='q'), vram, doorbell.view(fmt='Q'), mmio.view(fmt='I'), **chip)
  assert not adev.mmio[am.mmRCC_IOV_FUNC_IDENTIFIER] & 1, "a VF is not supported"
  adev.state[RESET] = getenv("AM_RESET", 0) == 1
  adev.vram_size = adev.mmio[0xde3] << 20 # mmRCC_CONFIG_MEMSIZE
  adev.gc_ver, adev.sdma_ver, adev.nbio_ver = adev.ip_ver[am.GC_HWIP], adev.ip_ver[am.SDMA0_HWIP], adev.ip_ver[am.NBIO_HWIP]
  adev.mp0_ver, adev.mp1_ver = adev.ip_ver[am.MP0_HWIP], adev.ip_ver[am.MP1_HWIP]
  adev.soc = import_soc(adev.gc_ver)

  # Registers, by name
  mods = [("mp", am.MP0_HWIP), ("hdp", am.HDP_HWIP), ("gc", am.GC_HWIP), ("mmhub", am.MMHUB_HWIP), ("osssys", am.OSSSYS_HWIP),
    ("nbio" if adev.gc_ver < (12,0,0) else "nbif", am.NBIO_HWIP)]
  if adev.sdma_ver in {(4,4,2), (4,4,4)}: mods += [("sdma", am.SDMA0_HWIP)]
  adev.regs = {}
  for prefix, hwip in mods: adev.regs |= import_asic_regs(prefix, adev.ip_ver[hwip], cls=functools.partial(AMDReg, bases=adev.regs_offset[hwip]))
  adev.regs |= import_asic_regs('mp', (11, 0, 0), cls=functools.partial(AMDReg, bases=adev.regs_offset[am.MP1_HWIP]))

  # Live AIDs like the kernel: 4 SDMAs per AID; the AID lives iff its group's alive-mask is 0xf/0x3/0xc.
  # Dead AIDs must never be touched via the indirect window: writes poison the whole fabric.
  live_sdma = {k for k in adev.regs_offset[am.SDMA0_HWIP] if k not in adev.harvested[am.SDMA0_HWIP]}
  max_aid = max((k >> 2 for k in adev.regs_offset[am.SDMA0_HWIP]), default=0)
  adev.aids = [0] + [aid for aid in range(1, max_aid + 1) if sum(1 << (i & 3) for i in live_sdma if i >> 2 == aid) in {0xf, 0x3, 0xc}]

  # Vram as it is given out: boot memory is where a partial boot finds it. The address space has 4 levels of page tables
  boot_size, vram_size = 3 << 20, adev.vram_size - ((384 << 20) if adev.gc_ver[:2] in {(9,4), (9,5)} else (64 << 20))
  adev.boot_mem, adev.phys_mem = TLSFAllocator(boot_size), TLSFAllocator(vram_size - boot_size, base=boot_size)
  root_pt, pte, pte_table = adev.boot_mem.alloc(0x1000, 0x1000), functools.partial(gmc_pte, adev), functools.partial(gmc_pte_table, adev)
  adev.vm = VM(adev.vram, adev.phys_mem, VA, root_pt, (39, 30, 21, 12), pte, pte_table)

  # The sw of the ip blocks. sdma before gfx: psp loads their firmware in this order
  for init_sw in [gmc_init_sw, ih_init_sw, psp_init_sw, smu_init_sw, sdma_init_sw, gfx_init_sw]: init_sw(adev)
  return adev

# AM boot process:
# The GPU being passed can be in one of several states: 1. Not initialized. 2. Initialized by amdgpu. 3. Initialized by AM.
# The 1st and 2nd states require a full GPU setup since their states are unknown. The 2nd state also requires a mode1 reset to
# reinitialize all components.
#
# The 3rd state can be set up partially to optimize boot time. In this case, only the GFX and SDMA IPs need to be initialized.
# To enable this, AM uses a separate boot memory that is guaranteed not to be overwritten. This physical memory is utilized for
# all blocks that are initialized only during the initial AM boot.
# To determine if the GPU is in the third state, AM uses regSCRATCH_REG7 as a flag.
# To determine if the previous AM session finalized correctly, AM uses regSCRATCH_REG6 as a flag.
def am_init(pci_dev:PCIDev) -> AMDev:
  adev = am_init_sw(pci_dev)
  am_run(adev, am_init_hw)

  # Booting done: the tmr has its size, the address space is empty
  psp_tmr_init(adev)
  adev.vram.view(adev.vm.root, 0x1000)[:] = bytes(0x1000)
  am_run(adev, gmc_flush_tlb)
  if DEBUG >= 2: print(f"am {adev.pci_dev.name}: boot done")
  return adev

def am_fini(adev):
  if DEBUG >= 2: print(f"am {adev.pci_dev.name}: Finalizing")
  ih_interrupt_handler(adev)
  am_run(adev, am_fini_hw)

def am_recover(adev, force=False) -> bool:
  if not force and not adev.state[FAULT]: return False
  if DEBUG >= 3: print(f"am {adev.pci_dev.name}: Start recovery")
  ih_interrupt_handler(adev)
  am_run(adev, am_recover_hw)
  if DEBUG >= 3: print(f"am {adev.pci_dev.name}: Recovery complete")
  return True
