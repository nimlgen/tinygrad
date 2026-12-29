import os, mmap, array, functools, ctypes, contextlib, select, struct, socket
from tinygrad.helpers import round_up, OSX
from tinygrad.runtime.autogen import libc, vfio
from tinygrad.runtime.support.memory import MMIOInterface, TLSFAllocator
from tinygrad.runtime.support.system import FileIOInterface, MAP_FIXED, flock_acquire, write_sysfs

MAP_LOCKED, MAP_POPULATE = 0 if OSX else 0x2000, getattr(mmap, "MAP_POPULATE", 0 if OSX else 0x008000)

def ipv4_to_gid(ip:str) -> bytes: return bytes(10) + b'\xff\xff' + socket.inet_aton(ip)

class _System:
  vfio:FileIOInterface|None = None
  iova = TLSFAllocator(12 << 40, base=4 << 40, block_size=0x1000)
  @functools.cached_property
  def pagemap(self) -> FileIOInterface:
    write_sysfs("/proc/sys/vm/compact_unevictable_allowed", "0", "Failed to disable migration of locked pages")
    return FileIOInterface("/proc/self/pagemap", os.O_RDONLY)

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

System = _System()

System = _System()

class PCIDevice:
  def __init__(self, devpref:str, pcibus:str):
    self.lock_fd = flock_acquire(f"{devpref.lower()}_{pcibus.lower()}.lock")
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

  def reset(self):
    if hasattr(self, "vfio_dev"): return vfio.VFIO_DEVICE_RESET(self.vfio_dev)
    os.system(f"sudo sh -c 'echo 1 > /sys/bus/pci/devices/{self.pcibus}/reset'")
  def read_config(self, offset:int, size:int): return int.from_bytes((r:=self.region())[0].read(size, True, r[1]+offset), 'little')
  def write_config(self, offset:int, value:int, size:int): (r:=self.region())[0].write(value.to_bytes(size, 'little'), True, r[1]+offset)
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
