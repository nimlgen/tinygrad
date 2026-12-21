from __future__ import annotations
import os, mmap, array, functools, ctypes, ctypes.util, select, contextlib, dataclasses, sys, struct, socket
import fcntl
from typing import Callable, cast
from tinygrad.device import BufferStorage, Buffer, BufferSpec, Device, Compiled
from tinygrad.helpers import round_up, getenv, OSX, temp, pluralize, DEV, to_name, to_function_name, unwrap
from tinygrad.dtype import dtypes, AddrSpace as UAddrSpace
from tinygrad.uop.ops import UOp, Ops, KernelInfo, uopfunc
from tinygrad.codegen.hcq2 import ccall
from tinygrad.runtime.autogen import libc, vfio
from tinygrad.runtime.support.memory import VirtMapping, AddrSpace, MMIOInterface, TLSFAllocator, MemoryManager

def filter_visible_devices(devs, device):
  assert (v:=getenv("HCQ_VISIBLE_DEVICES", "")) == "", f"HCQ_VISIBLE_DEVICES={v} is deprecated, use DEV={DEV.target(device, indices=v)} instead"
  if '-' in (idstr:=DEV.target(device).indices)[1:]: ids = list(range(int(idstr.split('-')[0]), int(idstr.split('-')[1])+1))
  else: ids = [int(x) for x in idstr.split(',') if x.strip()]
  assert all(x < len(devs) for x in ids), f"invalid visibility filter: {ids} ({pluralize('device', len(devs))} available)"
  return [devs[x] for x in ids] if ids else devs
def visible_device(devs, device:str, dev_id:int): # the one of the visible ones that the user asked for, and how many there are
  if dev_id < len(ds:=filter_visible_devices(devs, device)): return ds[dev_id], len(ds)
  raise RuntimeError(f"{device}:{dev_id} does not exist ({pluralize('device', len(ds))} available)")

class FileIOInterface:
  def __init__(self, path:str="", flags:int=os.O_RDONLY, fd:int|None=None):
    self.path:str = path
    self.fd:int = fd or os.open(path, flags)
  def __del__(self):
    if hasattr(self, 'fd'): os.close(self.fd)
  def ioctl(self, request, arg): return fcntl.ioctl(self.fd, request, arg)
  def mmap(self, start, sz, prot, flags, offset): return FileIOInterface._mmap(start, sz, prot, flags, self.fd, offset)
  def read(self, size=None, binary=False, offset=None):
    if offset is not None: return os.pread(self.fd, size, offset)
    with open(self.fd, "rb" if binary else "r", closefd=False) as file: return file.read(size)
  def write(self, content, binary=False, offset=None):
    if offset is not None: return os.pwrite(self.fd, content, offset)
    with open(self.fd, "wb" if binary else "w", closefd=False) as file: file.write(content)
  def listdir(self): return os.listdir(self.path)
  def seek(self, offset): os.lseek(self.fd, offset, os.SEEK_SET)
  @staticmethod
  def _mmap(start, sz, prot, flags, fd, offset):
    x = libc.mmap(start, sz, prot, flags, fd, offset)
    if x == 0xffffffffffffffff: raise OSError(f"Failed to mmap {sz} bytes at {hex(start)}: {os.strerror(ctypes.get_errno())}")
    return x
  @staticmethod
  def anon_mmap(start, sz, prot, flags, offset): return FileIOInterface._mmap(start, sz, prot, flags, -1, offset)
  @staticmethod
  def munmap(buf, sz): return libc.munmap(buf, sz)
  @staticmethod
  def exists(path): return os.path.exists(path)
  @staticmethod
  def readlink(path): return os.readlink(path)
  @staticmethod
  def eventfd(initval, flags=None): return FileIOInterface(fd=os.eventfd(initval, flags))

MAP_FIXED, MAP_FIXED_NOREPLACE = 0x10, 0x100000
MAP_LOCKED, MAP_POPULATE, MAP_NORESERVE = 0 if OSX else 0x2000, getattr(mmap, "MAP_POPULATE", 0 if OSX else 0x008000), 0x400

def ipv4_to_gid(ip:str) -> bytes: return bytes(10) + b'\xff\xff' + socket.inet_aton(ip)

class _System:
  vfio:FileIOInterface|None = None
  iova = TLSFAllocator(12 << 40, base=4 << 40, block_size=0x1000)
  def write_sysfs(self, path:str, value:str, msg:str, expected:str|None=None):
    if FileIOInterface(path, os.O_RDONLY).read().splitlines()[0] != (expected or value):
      os.system(cmd:=f"sudo sh -c 'echo {value} > {path}'")
      if FileIOInterface(path, os.O_RDONLY).read().splitlines()[0] != (expected or value): raise RuntimeError(f"{msg}. Please run {cmd} manually.")

  @functools.cached_property
  def atomic_lib(self): return ctypes.CDLL(ctypes.util.find_library('atomic')) if sys.platform == "linux" else None

  @functools.cached_property
  def libsys(self): return ctypes.CDLL(ctypes.util.find_library("System"))

  @functools.cached_property
  def pagemap(self) -> FileIOInterface:
    self.write_sysfs("/proc/sys/vm/compact_unevictable_allowed", "0", "Failed to disable migration of locked pages")
    return FileIOInterface("/proc/self/pagemap", os.O_RDONLY)

  @functools.cache
  def reserve_va(self, va_start, va_size):
    # cached, runs only once per range. used to not collide with other mappings.
    FileIOInterface.anon_mmap(va_start, va_size, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, 0)

  def memory_barrier(self): lib.atomic_thread_fence(__ATOMIC_SEQ_CST:=5) if (lib:=self.libsys if OSX else self.atomic_lib) is not None else None

  def lock_memory(self, addr:int, size:int):
    if libc.mlock(ctypes.c_void_p(addr), size): raise RuntimeError(f"Failed to lock memory at {addr:#x} with size {size:#x}")

  @functools.cache
  def vfio_group(self, grp:str) -> FileIOInterface:
    for dev in FileIOInterface(f"/sys/kernel/iommu_groups/{grp}/devices").listdir():
      if FileIOInterface.exists(drv:=f"/sys/bus/pci/devices/{dev}/driver") and not FileIOInterface.readlink(drv).endswith(("/vfio-pci", "/pcieport")):
        FileIOInterface(f"{drv}/unbind", os.O_WRONLY).write(dev)
    self.vfio = self.vfio or FileIOInterface("/dev/vfio/vfio", os.O_RDWR)
    vfio.VFIO_GROUP_SET_CONTAINER(group:=FileIOInterface(f"/dev/vfio/{grp}", os.O_RDWR), ctypes.c_int(self.vfio.fd))
    with contextlib.suppress(OSError): vfio.VFIO_SET_IOMMU(self.vfio, vfio.VFIO_TYPE1v2_IOMMU) # set iommu works only once for the fd.
    return group

  def vfio_map(self, vaddr:int, size:int, align:int=1) -> int:
    iova = self.iova.alloc(size, align)
    flags = vfio.VFIO_DMA_MAP_FLAG_READ | vfio.VFIO_DMA_MAP_FLAG_WRITE
    vfio.VFIO_IOMMU_MAP_DMA(self.vfio, vfio.struct_vfio_iommu_type1_dma_map(argsz=32, flags=flags, vaddr=vaddr, iova=iova, size=size))
    return iova

  def vfio_unmap(self, iova:int, size:int):
    vfio.VFIO_IOMMU_UNMAP_DMA(self.vfio, vfio.struct_vfio_iommu_type1_dma_unmap(argsz=24, iova=iova, size=size))
    self.iova.free(iova)

  def system_paddrs(self, vaddr:int, size:int) -> list[int]:
    if self.vfio is not None: return list(range(iova:=self.vfio_map(vaddr, size), iova + size, mmap.PAGESIZE))
    self.pagemap.seek(vaddr // mmap.PAGESIZE * 8)
    return [(x & ((1<<55) - 1)) * mmap.PAGESIZE for x in array.array('Q', self.pagemap.read(size//mmap.PAGESIZE*8, binary=True))]

  def alloc_sysmem(self, size:int, vaddr:int=0, contiguous:bool=False) -> tuple[MMIOInterface, list[int]]:
    assert not contiguous or size <= (2 << 20), "Contiguous allocation is only supported for sizes up to 2MB"
    size = round_up(size, mmap.PAGESIZE)
    flags = (libc.MAP_HUGETLB if contiguous and size > mmap.PAGESIZE and self.vfio is None else 0) | (MAP_FIXED if vaddr else 0)
    va = FileIOInterface.anon_mmap(vaddr, size, mmap.PROT_READ|mmap.PROT_WRITE, mmap.MAP_SHARED|mmap.MAP_ANONYMOUS|MAP_POPULATE|MAP_LOCKED|flags, 0)
    return MMIOInterface(va, size), self.system_paddrs(va, size)

  def pci_scan_bus(self, vendor:int, devices:tuple[tuple[int, tuple[int, ...]], ...], base_class:int|None=None) -> list[str]:
    all_devs = []
    if OSX:
      from tinygrad.runtime.autogen import iokit, corefoundation
      def read_prop(svc, key) -> int:
        cfkey = corefoundation.CFStringCreateWithCString(None, key.encode(), corefoundation.kCFStringEncodingUTF8)
        cfdata = ctypes.cast(iokit.IORegistryEntryCreateCFProperty(svc, ctypes.cast(cfkey, iokit.CFStringRef), None, 0), corefoundation.CFDataRef)
        corefoundation.CFDataGetBytes(cfdata, corefoundation.CFRange(0, corefoundation.CFDataGetLength(cfdata)), buf:=(ctypes.c_uint8*8)())
        return int.from_bytes(bytes(buf), "little")

      iokit.IOServiceGetMatchingServices(0, iokit.IOServiceMatching(b"IOPCIDevice"), ctypes.byref(iterator:=ctypes.c_uint()))
      while svc:=iokit.IOIteratorNext(iterator):
        if base_class is not None and read_prop(svc, "class-code") >> 16 != base_class: continue
        all_devs.append((v:=read_prop(svc, "vendor-id"), d:=read_prop(svc, "device-id"), f"{v:x}:{d:x}"))
    else:
      try: devs = FileIOInterface("/sys/bus/pci/devices")
      except FileNotFoundError: raise RuntimeError("no pcie")
      for pcibus in devs.listdir():
        if base_class is not None and int(FileIOInterface(f"/sys/bus/pci/devices/{pcibus}/class").read(), 16) >> 16 != base_class: continue
        all_devs.append((int(FileIOInterface(f"/sys/bus/pci/devices/{pcibus}/vendor").read(), 16),
                         int(FileIOInterface(f"/sys/bus/pci/devices/{pcibus}/device").read(), 16), pcibus))

    return sorted([val for vndr, device, val in all_devs if vndr == vendor and any((device & mask) in devlist for mask, devlist in devices)])

  @functools.cache
  def pci_probe_device(self, device:str, dev_id:int, vendor:int, devices:tuple[tuple[int, tuple[int, ...]], ...], base_class:int|None=None):
    return PCIDevice(device[:2], visible_device(self.pci_scan_bus(vendor, devices, base_class), device, dev_id)[0])

  def flock_acquire(self, name:str) -> int:
    os.umask(0) # Set umask to 0 to allow creating files with 0666 permissions

    # Avoid O_CREAT because we don’t want to re-create/replace an existing file (triggers extra perms checks) when opening as non-owner.
    if os.path.exists(lock_name:=temp(name)): self.lock_fd = os.open(lock_name, os.O_RDWR)
    else: self.lock_fd = os.open(lock_name, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o666)

    try: fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: raise RuntimeError(f"Failed to acquire lock file {name}. `sudo lsof {lock_name}` may help identify the process holding the lock.")

    return self.lock_fd

System = _System()

# *** PCI Devices

class PCIDevice:
  def __init__(self, devpref:str, pcibus:str):
    self.lock_fd = System.flock_acquire(f"{devpref.lower()}_{pcibus.lower()}.lock")
    self.pcibus, self.irq_poller, is_vfio = pcibus, None, FileIOInterface.exists(f"/sys/bus/pci/drivers/vfio-pci/{pcibus}") # no root needed

    try: is_vfio or FileIOInterface(f"/sys/bus/pci/devices/{self.pcibus}/enable", os.O_RDWR)
    except PermissionError: raise PermissionError(f"Cannot access PCI device {pcibus}: run `extra/amdpci/setup_python_cap.sh` or use sudo")

    if not is_vfio and FileIOInterface.exists(f"/sys/bus/pci/devices/{self.pcibus}/driver"):
      FileIOInterface(f"/sys/bus/pci/devices/{self.pcibus}/driver/unbind", os.O_WRONLY).write(self.pcibus)
    if not is_vfio and FileIOInterface.exists(f"/sys/bus/pci/devices/{self.pcibus}/driver"): raise RuntimeError(f"Driver is bound to {pcibus}")

    # remove sibling functions of the gpu, if any
    for fn in () if is_vfio else range(1, 8):
      if FileIOInterface.exists(sib:=f"/sys/bus/pci/devices/{self.pcibus[:-1]}{fn}"): FileIOInterface(f"{sib}/remove", os.O_WRONLY).write("1")

    if FileIOInterface.exists(grp:=f"/sys/bus/pci/devices/{self.pcibus}/iommu_group") and not is_vfio:
      if not FileIOInterface.exists("/sys/module/vfio_pci"): raise RuntimeError("IOMMU is on: run `sudo modprobe vfio-pci disable_idle_d3=1`")
      FileIOInterface(f"/sys/bus/pci/devices/{self.pcibus}/driver_override", os.O_WRONLY).write("vfio-pci")
      FileIOInterface("/sys/bus/pci/drivers_probe", os.O_WRONLY).write(self.pcibus)
      if devpref == "AM": FileIOInterface(f"/sys/bus/pci/devices/{self.pcibus}/reset_method", os.O_WRONLY).write("bus") # no flr on amd
    if FileIOInterface.exists(grp):
      group = System.vfio_group(FileIOInterface.readlink(grp).split('/')[-1])
      self.vfio_dev = FileIOInterface(fd=vfio.VFIO_GROUP_GET_DEVICE_FD(group, ctypes.create_string_buffer(self.pcibus.encode())))

      self.irq_fd = FileIOInterface.eventfd(0, 0)
      self.irq_poller = select.poll()
      self.irq_poller.register(self.irq_fd.fd, select.POLLIN)

      irqs = vfio.struct_vfio_irq_set(index=vfio.VFIO_PCI_MSI_IRQ_INDEX, flags=vfio.VFIO_IRQ_SET_DATA_EVENTFD|vfio.VFIO_IRQ_SET_ACTION_TRIGGER,
        argsz=ctypes.sizeof(vfio.struct_vfio_irq_set) + ctypes.sizeof(ctypes.c_int), count=1)
      vfio.VFIO_DEVICE_SET_IRQS(self.vfio_dev, (ctypes.c_byte * irqs.argsz).from_buffer(bytearray(bytes(irqs)) + struct.pack('i', self.irq_fd.fd)))
    else: FileIOInterface(f"/sys/bus/pci/devices/{self.pcibus}/enable", os.O_RDWR).write("1")

  def alloc_sysmem(self, size:int, vaddr:int=0, contiguous:bool=False) -> tuple[MMIOInterface, list[int]]:
    return System.alloc_sysmem(size, vaddr, contiguous)

  def reset_lock(self, lock=True): fcntl.lockf(self.lock_fd, fcntl.LOCK_EX if lock else fcntl.LOCK_UN)
  def reset(self):
    if hasattr(self, "vfio_dev"): return vfio.VFIO_DEVICE_RESET(self.vfio_dev)
    os.system(f"sudo sh -c 'echo 1 > /sys/bus/pci/devices/{self.pcibus}/reset'")
  def read_config(self, offset:int, size:int): return int.from_bytes((r:=self.region())[0].read(size, True, r[1]+offset), 'little')
  def write_config(self, offset:int, value:int, size:int): (r:=self.region())[0].write(value.to_bytes(size, 'little'), True, r[1]+offset)
  def write_config_flush(self, offset:int, value:int, size:int):
    self.write_config(offset, value, size)
    self.read_config(offset, size)

  @functools.cache
  def region(self, idx:int=vfio.VFIO_PCI_CONFIG_REGION_INDEX) -> tuple[FileIOInterface, int]: # fd and offset of a bar or the config space
    if hasattr(self, "vfio_dev"): return self.vfio_dev, idx << 40 # VFIO_PCI_OFFSET_SHIFT
    return FileIOInterface(f"/sys/bus/pci/devices/{self.pcibus}/{f'resource{idx}' if idx < 6 else 'config'}", os.O_RDWR|os.O_SYNC|os.O_CLOEXEC), 0
  @functools.cache
  def _sysfs_bar(self, bar_idx:int) -> tuple[int, int]:
    s, e, _ = FileIOInterface(f"/sys/bus/pci/devices/{self.pcibus}/resource", os.O_RDONLY).read().splitlines()[bar_idx].split()
    return int(s, 16), int(e, 16) - int(s, 16) + 1
  def bar_size(self, bar_idx:int) -> int: return self._sysfs_bar(bar_idx)[1]
  @functools.cache
  def bar_info(self, bar_idx:int) -> tuple[int, int]: # bus address and size. under vfio, the bar is iommu-mapped here (slow for large bars)
    addr, sz = self._sysfs_bar(bar_idx)
    if hasattr(self, "vfio_dev"): addr = System.vfio_map(self.map_bar(bar_idx, size=sz).addr, sz, sz)
    return addr, sz
  def map_bar(self, bar:int, off:int=0, addr:int=0, size:int|None=None, fmt='B') -> MMIOInterface:
    (fd, base), sz = self.region(bar), size or (self.bar_size(bar) - off)
    libc.madvise(loc:=fd.mmap(addr, sz, mmap.PROT_READ|mmap.PROT_WRITE, mmap.MAP_SHARED|(MAP_FIXED if addr else 0), base+off), sz, libc.MADV_DONTFORK)
    return MMIOInterface(loc, sz, fmt=fmt)
  def resize_bar(self, bar_idx:int):
    rpath = f"/sys/bus/pci/devices/{self.pcibus}/resource{bar_idx}_resize"
    try: FileIOInterface(rpath, os.O_RDWR).write(str(int(FileIOInterface(rpath, os.O_RDONLY).read(), 16).bit_length() - 1))
    except OSError as e: raise RuntimeError(f"Cannot resize BAR {bar_idx}: {e}. Ensure the resizable BAR option is enabled.") from e

@dataclasses.dataclass
class PCIAllocationMeta: mapping:VirtMapping; has_cpu_mapping:bool; hMemory:int=0 # noqa: E702

class PCIIfaceBase:
  @property
  def host(self) -> str|None: return None # the cpu the device is on, when it is not this machine
  def is_bar_small(self) -> bool: return self.pci_dev.bar_size(self.vram_bar) == (256 << 20)

  def __init__(self, dev, dev_id, vendor, devices:tuple[tuple[int, tuple[int, ...]], ...], vram_bar, va_start, va_size,
               dev_impl_t, base_class:int|None=None):
    self.pci_dev = System.pci_probe_device(dn:=dev.__class__.__name__[:-6], dev_id, vendor, devices, base_class=base_class)
    System.reserve_va(va_start, va_size)
    with contextlib.suppress(Exception): self.pci_dev.resize_bar(vram_bar)
    self.dev_impl = dev_impl_t(self.pci_dev)
    self.dev, self.vram_bar, self.count = dev, vram_bar, len(filter_visible_devices(System.pci_scan_bus(vendor, devices, base_class), dn))

  def alloc(self, size:int, host=False, uncached=False, cpu_access=False, contiguous=False, force_devmem=False, zero=False,
            **kwargs) -> BufferStorage:
    should_use_sysmem = host or (cpu_access and self.is_bar_small() and not force_devmem)

    # Align size to huge pages for large allocations, otherwise the unaligned tail falls back to 4KB pages, increasing TLB pressure.
    size = round_up(size, mmap.PAGESIZE if should_use_sysmem else ((2 << 20) if size >= (8 << 20) else (4 << 10)))

    if should_use_sysmem:
      vaddr = self.dev_impl.mm.alloc_vaddr(size:=round_up(size, mmap.PAGESIZE), align=mmap.PAGESIZE)
      memview, paddrs = self.pci_dev.alloc_sysmem(size, vaddr=vaddr, contiguous=contiguous)
      mapping = self.dev_impl.mm.map_range(vaddr, size, [(paddr, 0x1000) for paddr in paddrs], aspace=AddrSpace.SYS, snooped=True, uncached=True)
      return BufferStorage(vaddr, PCIAllocationMeta(mapping, has_cpu_mapping=True, hMemory=paddrs[0]), memview)

    mapping = self.dev_impl.mm.valloc(size:=round_up(size, 0x1000), uncached=uncached, contiguous=cpu_access, zero=zero)
    barview = self.pci_dev.map_bar(bar=self.vram_bar, off=mapping.paddrs[0][0], size=mapping.size) if cpu_access else None
    return BufferStorage(mapping.va_addr, PCIAllocationMeta(mapping, cpu_access, hMemory=mapping.paddrs[0][0]), barview)

  def free(self, storage:BufferStorage):
    if storage.meta.mapping.aspace is AddrSpace.PHYS: self.dev_impl.mm.vfree(storage.meta.mapping)
    elif hasattr(self.pci_dev, "vfio_dev"): System.vfio_unmap(storage.meta.hMemory, storage.meta.mapping.size)
    if storage.meta.has_cpu_mapping and type(storage.host) is MMIOInterface: FileIOInterface.munmap(storage.host.addr, storage.host.nbytes)

  def unmap(self, mapping:BufferStorage):
    self.dev_impl.mm.unmap_range(*mapping.meta[:2])
    if mapping.meta[2] is not None: System.vfio_unmap(mapping.meta[2], mapping.meta[1])

  def p2p_paddrs(self, paddrs:list[tuple[int,int]]) -> tuple[list[tuple[int,int]], AddrSpace]:
    return [(p + self.pci_dev.bar_info(self.vram_bar)[0], sz) for p, sz in paddrs], AddrSpace.SYS

  def storage(self, mem:MMIOInterface, paddrs:list[int], snooped:bool=True) -> BufferStorage:
    va = MemoryManager.alloc_vaddr(size:=round_up(mem.nbytes, 0x1000), 0x1000)
    mapping = VirtMapping(va, size, [(p, 0x1000) for p in paddrs], AddrSpace.SYS, uncached=True, snooped=snooped)
    return BufferStorage(va, PCIAllocationMeta(mapping, True), mem)
  def buffer(self, mem:MMIOInterface, paddrs:list[int], snooped:bool=True) -> Buffer:
    return Buffer(self.dev.device, mem.nbytes, opaque=self.storage(mem, paddrs, snooped))

  def map(self, b:Buffer) -> BufferStorage:
    if (host:=b.device.split(":")[0] in {"CPU", "PYTHON", "NPY"}):
      on_host = getattr(b.host, "node", None) is Device[self.host or "CPU"].node
      if not on_host: raise RuntimeError(f"host memory is not on the node of {self.dev.device}")
      if b._buf % 0x1000: raise RuntimeError("Host mapping requires a page-aligned address")
      lo, size = b._buf, round_up(b.nbytes, 0x1000)
      if not self.dev_impl.mm.va_base <= lo < lo + size <= self.dev_impl.mm.va_base + (1 << self.dev_impl.mm.va_bits):
        raise RuntimeError(f"Host address {lo:#x} is outside the GPU virtual address range")
      if self.host is None: System.lock_memory(lo, size)
      paddrs = [(x, 0x1000) for x in (host_paddrs(self.host, lo, size) if self.host is not None else System.system_paddrs(lo, size))]
      aspace, snooped, uncached = AddrSpace.SYS, True, True
      if b.options.cpu_access: lo = self.dev_impl.mm.alloc_vaddr(size) # nv semaphores only reach 40 bits
    elif isinstance(ifa:=getattr(Device[b.device], "iface", None), PCIIfaceBase) and ifa.host == self.host:
      if ifa.is_bar_small(): raise RuntimeError(f"P2P mapping not supported for small bar devices: {b.device} -> {self.dev.device}")
      lo, size, snooped, uncached = b._buf, b.meta.mapping.size, True, b.meta.mapping.uncached
      if b.meta.mapping.aspace is AddrSpace.SYS: paddrs, aspace = b.meta.mapping.paddrs, AddrSpace.SYS
      else: paddrs, aspace = ifa.p2p_paddrs(b.meta.mapping.paddrs)
    else: raise RuntimeError(f"map failed: {b.device} -> {self.dev.device}")

    self.dev_impl.mm.map_range(lo, size, paddrs, aspace=aspace, snooped=snooped, uncached=uncached)
    return BufferStorage(lo, (lo, size, paddrs[0][0] if host and hasattr(self.pci_dev, "vfio_dev") else None))

# *** a pci device as its host sees it: what a driver's programs are written against

@dataclasses.dataclass(frozen=True)
class PCIDev:
  name: str
  cfg: UOp # on its host: the fd of its config space and its offset in it
  bars: dict[int, UOp] # volatile buffers of its host
  setup: Callable[[UOp], UOp] # what its host does again once the device was reset

def pci_dev(name:str, cfg:UOp, bars:dict[int, tuple[int, int]], setup:Callable[[UOp], UOp]=lambda dep: dep) -> PCIDev: # bars: address and size
  mem = {i: UOp.extern((size,), dtypes.uint8, cfg.device, to_name(name, f"bar{i}")) for i, (_, size) in bars.items()}
  for i, (addr, size) in bars.items():
    Compiled.link_bufs[mem[i].arg.name] = Buffer(cfg.device, size, options=BufferSpec(external_ptr=addr, nolru=True), preallocate=True)
  return PCIDev(name, cfg, {i: u.replace(arg=dataclasses.replace(u.arg, volatile=True)) for i, u in mem.items()}, setup)

def host_for(dep:UOp, n:int, body:Callable[[UOp, UOp], UOp]) -> UOp: # body(dep, i) n times
  i = UOp.range(n, next(UOp.unique_num), dtype=dtypes.int)
  return dep.after(UOp(Ops.NOOP).after(body(dep.after(i), i)).end(i))

def host_run(call:UOp): # a function of a host, run there now
  from tinygrad.engine.realize import run_linear, link_linear
  from tinygrad.codegen.compile import compile_linear
  run_linear(link_linear(compile_linear(UOp(Ops.LINEAR, src=(call,)), beam=0, cache=True)), update_stats=False)

# *** linux as programs of a host. python and they share a megabyte of it: two words, a path at byte 16, the bytes of a file at 256

@uopfunc
def sys_file(mem:UOp, fn) -> UOp: # read or write the file: word 0 is the offset, then what the call gave. word 1 is the size
  words, fd = mem.bitcast(dtypes.int64), UOp.placeholder((1,), dtypes.int32, addrspace=UAddrSpace.REG)
  flags = UOp.const(os.O_RDONLY if fn is libc.pread else os.O_WRONLY, dtypes.int32)
  fd = fd.after(fd.index(0).store(UOp.native("open", dtype=dtypes.int32).call(mem.index(16), flags)))
  done = ccall(fn, fd.index(0).load(), mem.index(256), words.index(1).load().cast(dtypes.uint64), words.index(0).load())
  return ccall(libc.close, fd.after(words.index(0).store(done)).index(0).load()).sink()

@uopfunc
def sys_map(mem:UOp) -> UOp: # open the file for good: word 0 is the size, then its fd. word 1 is where it is mapped
  words, fd = mem.bitcast(dtypes.int64), UOp.placeholder((1,), dtypes.int32, addrspace=UAddrSpace.REG)
  fd = fd.after(fd.index(0).store(UOp.native("open", dtype=dtypes.int32).call(mem.index(16), UOp.const(os.O_RDWR | os.O_SYNC, dtypes.int32))))
  size, prot = words.after(fd).index(0).load().cast(dtypes.uint64), mmap.PROT_READ | mmap.PROT_WRITE
  addr = ccall(libc.mmap, UOp.const(0, dtypes.uint64), size, prot, mmap.MAP_SHARED, fd.index(0).load(), UOp.const(0, dtypes.int64))
  mapped = words.index(1).store(addr.cast(dtypes.int64))
  return words.after(mapped).index(0).store(fd.index(0).load().cast(dtypes.int64)).sink()

def host_sys(host:str, prg, path:str, words:tuple[int, int], data:bytes=b"", **kwargs) -> MMIOInterface: # the megabyte once prg ran
  if (name:=to_name(host, "sys")) not in Compiled.link_bufs:
    Compiled.link_bufs[name] = Buffer(host, 1 << 20, options=BufferSpec(nolru=True), preallocate=True)
  mem, view = UOp.extern((1 << 20,), dtypes.uint8, host, name), unwrap(cast(Buffer, Compiled.link_bufs[name]).host)
  view[:256 + len(data)] = struct.pack('<2q', *words) + path.encode().ljust(240, b"\0") + data
  host_run(UOp.sink(prg(mem, **kwargs), arg=KernelInfo("host_" + kwargs.get("name", prg.__name__), optimized=True)).call())
  return view

def host_file(host:str, path:str, data:bytes|int, off:int=0) -> bytes: # write data to a file of the host, or read that many bytes of it
  if isinstance(data, bytes): return bytes(host_sys(host, sys_file, path, (off, len(data)), data, fn=libc.pwrite, name="sys_write")[:8])
  out = host_sys(host, sys_file, path, (off, data), fn=libc.pread, name="sys_read")
  return bytes(out[256:256 + max(struct.unpack_from('<q', out[:8])[0], 0)])

@uopfunc
def sys_lock(mem:UOp) -> UOp: # the pages of word 1 bytes at word 0 stay where they are
  return ccall(libc.mlock, *[mem.bitcast(dtypes.uint64).index(i).load() for i in range(2)]).sink()

def host_paddrs(host:str, vaddr:int, size:int) -> list[int]: # where the pages of its memory are, from now on
  host_sys(host, sys_lock, "", (vaddr, size))
  chunks = [host_file(host, "/proc/self/pagemap", min(size - i, 1 << 28) // 0x1000 * 8, (vaddr + i) // 0x1000 * 8) for i in range(0, size, 1 << 28)]
  return [(x & ((1 << 55) - 1)) * 0x1000 for x in array.array('Q', b"".join(chunks))]

def pci_list(host:str, vendor:int, devices:tuple[int, ...]) -> list[str]: # the devices of a host: bus and devfn, then vendor and device
  rows = [line.split() for line in host_file(host, "/proc/bus/pci/devices", 1 << 19).decode().splitlines()]
  found = [int(row[0], 16) for row in rows if int(row[1][:4], 16) == vendor and int(row[1][4:], 16) in devices]
  return [f"0000:{x >> 8:02x}:{(x >> 3) & 0x1f:02x}.{x & 7}" for x in found]

def pci_open(host:str, pcibus:str) -> PCIDev: # sysfs gives a device to its user: no driver on it, no functions next to it, enabled, bars mapped
  sysfs, name = f"/sys/bus/pci/devices/{pcibus}/", to_function_name(f"{host}_{pcibus}")
  writes = [("driver/unbind", pcibus), *[(f"../{pcibus[:-1]}{fn}/remove", "1") for fn in range(1, 8)], ("enable", "1")]
  for path, value in writes: host_file(host, sysfs + path, value.encode())
  host_file(host, "/proc/sys/vm/compact_unevictable_allowed", b"0") # its locked pages stay where they are
  rows = [[int(x, 16) for x in line.split()] for line in host_file(host, sysfs + "resource", 4096).decode().splitlines()[:6]]
  sizes = {i: end - start + 1 for i, (start, end, flags) in enumerate(rows) if flags & 0x200} # memory, not io ports
  fd, _ = struct.unpack_from('<2q', host_sys(host, sys_map, sysfs + "config", (0, 0))[:16])
  if fd < 0: raise PermissionError(f"Cannot access PCI device {pcibus} on {host}: run `extra/amdpci/setup_python_cap.sh` or use sudo")
  Compiled.link_bufs[to_name(name, "cfg")] = Buffer(host, 16, options=BufferSpec(nolru=True), initial_value=struct.pack('<2q', fd, 0))
  bars = {i: (struct.unpack_from('<2q', host_sys(host, sys_map, sysfs + f"resource{i}", (size, 0))[:16])[1], size) for i, size in sizes.items()}
  return pci_dev(name, UOp.extern((2,), dtypes.int64, host, to_name(name, "cfg")), bars)

@uopfunc
def pci_cfg(cfg:UOp, fn, off:UOp, val:UOp, size:UOp, out:UOp) -> UOp: # out is the word of the config space, pwrite writes val
  out = out.after(out.index(0).store(val))
  fd, base = cfg.index(0).load().cast(dtypes.int32), cfg.index(1).load()
  return ccall(fn, fd, out.index(0), size.cast(dtypes.uint64), base + off.cast(dtypes.int64)).sink()

def RCFG(dep:UOp, cfg:UOp, off:UOp|int, size:UOp|int, fn=libc.pread, val:UOp|int=0) -> tuple[UOp, UOp]: # a word of the config space, after dep
  word = UOp.placeholder((1,), dtypes.uint32, addrspace=UAddrSpace.REG)
  args = (UOp.const(off, dtypes.int32), UOp.const(val, dtypes.uint32), UOp.const(size, dtypes.uint8)) # narrow: a call is cheap on a small host
  dep = dep.after(pci_cfg(cfg.after(dep), fn, *args, word.index(0), name=f"pci_{fn.__name__}")) # a name each: they share no program
  return dep, word.after(dep).index(0).load()

def WCFG(dep:UOp, cfg:UOp, off:UOp|int, val:UOp|int, size:UOp|int) -> UOp: # read back to flush
  return RCFG(RCFG(dep, cfg, off, size, libc.pwrite, val)[0], cfg, off, size)[0]

if DEV.interface.startswith("MOCK"): from test.mockgpu.mockgpu import MockFileIOInterface as FileIOInterface  # noqa: F401 # pylint: disable=unused-import

# *** the iface of a pci device whose driver is programs on its host: a node, or this machine. in front of the device's pci iface

class REMOTEIfaceBase(PCIIfaceBase):
  @property
  def host(self) -> str: return self.pci_dev.cfg.device
  def is_bar_small(self) -> bool: return self.dev_impl.vram.nbytes == (256 << 20)

  def __init__(self, dev, dev_id, vendor:int, devices:tuple[int, ...], dev_impl_t): # pylint: disable=super-init-not-called
    self.dev = dev
    self.pci_dev, self.count = self.open(dev_id, vendor, devices)
    self.dev_impl = dev_impl_t(self.pci_dev)

  def open(self, dev_id:int, vendor:int, devices:tuple[int, ...]) -> tuple[PCIDev, int]: # on the node of REMOTE=host:port, or on this machine
    host = f"CPU:{remote}" if (remote:=getenv("REMOTE", "")) else "CPU"
    pcibus, count = visible_device(pci_list(host, vendor, devices), name:=self.dev.__class__.__name__[:-6], dev_id)
    if not remote: System.flock_acquire(f"{name[:2].lower()}_{pcibus.lower()}.lock") # one user of this machine's device, whatever its driver
    return pci_open(host, pcibus), count

  def alloc(self, size:int, host=False, uncached=False, cpu_access=False, contiguous=False, force_devmem=False, zero=False,
            **kwargs) -> BufferStorage: # everything, even host-style signals, lives in vram: a view of it is its host's view of the bar
    size, cpu_access = round_up(size, (2 << 20) if size >= (8 << 20) else 0x1000), cpu_access or host
    mapping = self.dev_impl.mm.valloc(size, uncached=uncached, contiguous=cpu_access, zero=zero)
    view = self.dev_impl.vram.view(mapping.paddrs[0][0], mapping.size) if cpu_access else None
    return BufferStorage(mapping.va_addr, PCIAllocationMeta(mapping, False, hMemory=mapping.paddrs[0][0]), view) # the bar's mapping stays
