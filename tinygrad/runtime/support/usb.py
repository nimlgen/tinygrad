import ctypes, struct, functools, itertools, subprocess, tempfile, pathlib, re
from dataclasses import dataclass, field
from typing import Callable
from tinygrad.runtime.autogen import libusb, libc, pci
from tinygrad.helpers import DEBUG, to_mv, round_up, ceildiv, to_tuple, unwrap, to_function_name, diskcache
from tinygrad.dtype import dtypes, DType, AddrSpace
from tinygrad.uop.ops import AxisType, KernelInfo, UOp, UPat, Ops, PatternMatcher, uopfunc, graph_rewrite
from tinygrad.device import Buffer, BufferSpec, Compiled, Device, Node, is_iface_usb, host_of
from tinygrad.codegen import to_program
from tinygrad.codegen.hcq2 import HCQ_DEVS, ccall, patch, to_name, get_time_ms, layout_args, get_call_kernel_args
from tinygrad.codegen.compile import lower_call
from tinygrad.runtime.support.memory import TLSFAllocator
from tinygrad.runtime.support.system import PCIDev, pci_dev, host_run, host_for, RCFG, WCFG
from tinygrad.runtime.support import c
from tinygrad.runtime.support.compiler_cpu import SDCC

def alloc_cbuffer(sz:int) -> tuple[ctypes.Array, memoryview]: return (buf:=(ctypes.c_ubyte * sz)()), to_mv(ctypes.addressof(buf), sz)
def checked(fn):
  @functools.wraps(fn)
  def wrapper(*args):
    if (rc:=fn(*args)) < 0: raise RuntimeError(f"{fn.__name__}: {ctypes.string_at(libusb.libusb_strerror(rc)).decode()}")
    return rc
  return wrapper

class USB3:
  @staticmethod
  @functools.cache
  def ctx():
    ctx = c.init_c_var(ctypes.POINTER(libusb.struct_libusb_context), checked(libusb.libusb_init))
    if DEBUG >= 6: checked(libusb.libusb_set_option)(ctx, libusb.LIBUSB_OPTION_LOG_LEVEL, 4)
    return ctx

  @classmethod
  @functools.cache
  def list_devices(cls, vendor:int, dev:int) -> list[tuple[c.POINTER[libusb.struct_libusb_device], str]]:
    ret = []
    for i in range(checked(libusb.libusb_get_device_list)(cls.ctx(), devs:=ctypes.POINTER(ctypes.POINTER(libusb.struct_libusb_device))())):
      desc = c.init_c_var(libusb.struct_libusb_device_descriptor, lambda x: checked(libusb.libusb_get_device_descriptor)(devs[i], x))
      if (desc.idVendor, desc.idProduct) == (vendor, dev):
        ret.append((libusb.libusb_ref_device(devs[i]), f"usb:{libusb.libusb_get_bus_number(devs[i])}-{libusb.libusb_get_device_address(devs[i])}"))
    libusb.libusb_free_device_list(devs, 1)
    return ret

  def __init__(self, dev:c.POINTER[libusb.struct_libusb_device], *args, **kwargs):
    self._transferred = ctypes.c_int(0)
    self._bulk_buf, self._bulk_mv = alloc_cbuffer(4 << 20)
    self._ctrl_buf, self._ctrl_mv = alloc_cbuffer(0x1000)

    self.handle = c.init_c_var(c.POINTER[libusb.struct_libusb_device_handle], lambda x: checked(libusb.libusb_open)(dev, x))

    # Read product string descriptor
    _buf = (ctypes.c_ubyte * 256)()
    _desc = libusb.struct_libusb_device_descriptor()
    checked(libusb.libusb_get_device_descriptor)(libusb.libusb_get_device(self.handle), ctypes.byref(_desc))
    _ret = checked(libusb.libusb_get_string_descriptor_ascii)(self.handle, _desc.iProduct, _buf, 256)
    product = bytes(_buf[:_ret]).decode("ascii", errors="replace")
    assert product.startswith("custom") or product.startswith("AS2462")

    # Detach kernel driver if needed
    if checked(libusb.libusb_kernel_driver_active)(self.handle, 0):
      checked(libusb.libusb_detach_kernel_driver)(self.handle, 0)
      checked(libusb.libusb_reset_device)(self.handle)

    # Set configuration and claim interface
    checked(libusb.libusb_set_configuration)(self.handle, 1)
    checked(libusb.libusb_claim_interface)(self.handle, 0)
    checked(libusb.libusb_set_interface_alt_setting)(self.handle, 0, 0)

  def control(self, request:int, value:int=0, index:int=0, data:bytes=b'', timeout:int=1000, length:int=0) -> memoryview: # in when length
    self._ctrl_mv[:len(data)], n = data, length or len(data)
    got = checked(libusb.libusb_control_transfer)(self.handle, 0xC0 if length else 0x40, request, value, index, self._ctrl_buf, n, timeout)
    if got != n: raise RuntimeError(f"control 0x{request:02X} short: {got}/{n} bytes")
    return self._ctrl_mv[:length]

  def bulk(self, data:bytes=b'', timeout:int=1000, length:int=0) -> memoryview: # in on 0x81 when length, else out on 0x02
    if (n:=length or len(data)) > len(self._bulk_mv): self._bulk_buf, self._bulk_mv = alloc_cbuffer(n)
    self._bulk_mv[:len(data)] = data
    checked(libusb.libusb_bulk_transfer)(self.handle, 0x81 if length else 0x02, self._bulk_buf, n, self._transferred, timeout)
    if self._transferred.value != n: raise RuntimeError(f"bulk {'IN' if length else 'OUT'} short: {self._transferred.value}/{n} bytes")
    return self._bulk_mv[:length]

@dataclass
class ASM24: # the controller: its 8051 runs the programs we link and load into its code ram, the map of its memory is ours
  usb: USB3
  device: str
  exports: dict[str, int] # what its programs link against: the firmware's libc, the code ram is theirs from where the libc ends
  link: Buffer # its 8051's runs and its gpu's copies, a failed run is the gpu's error
  bufs: TLSFAllocator = field(default_factory=lambda: TLSFAllocator(0x3000, base=0x1000))
  data: int = 0x4000 # static values of programs, up to the external stack at 0x5C00
  loaded: dict[tuple[bytes, str, tuple[tuple[str, int], ...]], tuple[int, int]] = field(default_factory=dict) # programs in the code ram, their end
  cells: dict[tuple[str, int], int] = field(default_factory=dict) # the addresses of the buffers of the link on devices, they stay

def asm24_read(ctrl:ASM24, at:int, n:int) -> bytes: # its xdata is below 64 KB: 0xE4. the gpu's memory at its pcie address: 0xF0, bulk in
  if at < 0x10000: return b''.join(bytes(ctrl.usb.control(0xE4, at + off, length=min(0xFF, n - off))) for off in range(0, n, 0xFF))
  assert n % 4 == 0 and at % 4 == 0, f"pcie reads are whole dwords, got {at=:#x} {n=}"
  ctrl.usb.control(0xF0, 0x0F20, 2, struct.pack('<QI', at, n // 4), 5000)
  return bytes(ctrl.usb.bulk(length=n, timeout=30000))

def asm24_write(ctrl:ASM24, at:int, data:bytes): # its xdata: 0xF4, the sram's window 0xF2. the gpu's memory: 0xF0 then bulk out
  if at == 0xf000: # the sram in whole sectors
    ctrl.usb.control(0xF2, value=ceildiv(len(data), 512), index=ceildiv(len(data), 0x4000) << 8)
    ctrl.usb.bulk(data.ljust(round_up(len(data), 512), b'\0'))
  elif at < 0x10000:
    for off in range(0, len(data), 512): ctrl.usb.control(0xF4, at + off, 0, data[off:off+512])
  else:
    assert len(data) % 4 == 0 and at % 4 == 0, f"pcie writes are whole dwords, got {at=:#x} n={len(data)}"
    for off in range(0, len(data), STREAM):
      ctrl.usb.control(0xF0, 0x0F60, 1, struct.pack('<QI', at + off, len(chunk:=data[off:off+STREAM]) // 4), 5000)
      ctrl.usb.bulk(chunk)

def asm24_sym(ctrl:ASM24, sym:str) -> int: # a buffer of the link is at its address here, a cell holds its address on a device
  from tinygrad.engine.realize import LinkCtx, resolve_extern
  name, _, dev = sym.partition("__")
  buf = resolve_extern(LinkCtx([]), UOp.extern((1,), dtypes.uint8, ctrl.device, name))
  if not dev: return buf.getaddr(ctrl.device).val
  if (cell:=ctrl.cells.get((sym, val:=buf.getaddr(bytes.fromhex(dev).decode()).val))) is None:
    asm24_write(ctrl, cell:=ctrl.cells.setdefault((sym, val), ctrl.bufs.alloc(8)), struct.pack('<Q', val))
  return cell

@diskcache
def asm24_link(lib:bytes, name:str, flags:tuple[str, ...]) -> tuple[str, ...]: # the hex records and the map of a program linked where it loads
  with tempfile.TemporaryDirectory() as d:
    pathlib.Path(d, "p.rel").write_bytes(lib)
    pathlib.Path(d, "p.lst").touch()
    ret = subprocess.run([*SDCC, "--nostdlib", *flags, "p.rel"], cwd=d, capture_output=True, text=True)
    if "Insufficient" in ret.stderr: raise MemoryError(f"8051 code or data ram is full: {name} does not fit")
    if ret.returncode: raise RuntimeError(f"8051 link of {name} failed: {ret.stdout}{ret.stderr}")
    return tuple(pathlib.Path(d, f"p.{ext}").read_text() for ext in ("ihx", "map"))

def asm24_load(ctrl:ASM24, lib:bytes, name:str, links:tuple[tuple[str, int], ...]) -> int: # linked at the end of the code and data, then loaded
  links += tuple((f"L_{s}", asm24_sym(ctrl, s)) for s in sorted(set(re.findall(r"S _L_(\w+) Ref", lib.decode(errors="ignore")))))
  if (prg:=ctrl.loaded.get(key:=(lib, name, links))) is not None: return prg[0] # programs of the same code load once
  code = max([end for _, end in ctrl.loaded.values()], default=ctrl.exports["code"])
  known = {**ctrl.exports, **{f"_{n}": a for n, a in links}}
  syms = [f"-Wl-g{n}={a:#x}" for n, a in known.items() if f"S {n} Ref".encode() in lib] # the linker refuses a symbol nobody uses
  locs = ["--code-loc", hex(code), "--xram-loc", hex(ctrl.data), "--xram-size", hex(0x5C00 - ctrl.data)] # up to the external stack
  ihx, sym = asm24_link(lib, name, (*locs, "--data-loc", "0x43", "--iram-size", "0x80", "-Wl-bBSEG=2", *syms))

  # the image from its hex records, loaded 512 bytes a transfer
  recs = [(int(line[3:7], 16) - code, bytes.fromhex(line[9:-2])) for line in ihx.splitlines() if line[7:9] == "00"]
  image = bytearray(max(at + len(rec) for at, rec in recs))
  for at, rec in recs: image[at:at + len(rec)] = rec
  if DEBUG >= 2: print(f"8051 {name}: {len(image)} bytes of code at {code:#x}")
  for off in range(0, len(image), 512): ctrl.usb.control(0xF4, code + off, 1, image[off:off+512])
  ctrl.data += int(unwrap(re.search(r"C:\s+([0-9A-F]{8})\s+l_XSEG\s", sym)).group(1), 16)
  ctrl.loaded[key] = (int(unwrap(re.search(rf"C:\s+([0-9A-F]{{8}})\s+_{name}\s", sym)).group(1), 16), code + len(image))
  return ctrl.loaded[key][0]

@functools.cache
def asm24(pcibus:str) -> ASM24: # one handle per controller: its gpu and its 8051 share it
  usb = USB3(next(d for d, n in asm24_list() if n == pcibus))
  if (ltssm:=usb.control(0xE4, 0xB450, length=1)[0]) != 0x78: raise RuntimeError(f"PCIe link not up (LTSSM=0x{ltssm:02X}), custom firmware not ready")
  text = b''.join(bytes(usb.control(0xF6, off, length=0xFF)) for off in range(0, 1020, 0xFF)).rstrip(b'\0').decode()
  words = struct.pack('2Q', *[ctypes.addressof(x.contents) for x in (usb.handle, USB3.ctx())]).ljust(HOST_SIZE, b'\0')
  ctrl = ASM24(usb, f"CPU:{pcibus}", {n: int(a, 16) for n, a in (kv.split("=") for kv in text.split())},
               Buffer("CPU", HOST_SIZE, options=BufferSpec(nolru=True), initial_value=words))
  Compiled.link_bufs[to_name(ctrl.device, "usb_host")] = ctrl.link
  return ctrl

def asm24_unload(ctrl:ASM24): ctrl.loaded, ctrl.data = {}, 0x4000

def asm24_node(ctrl:ASM24) -> Node:
  load, unload = functools.partial(asm24_load, ctrl), functools.partial(asm24_unload, ctrl)
  read, write = functools.partial(asm24_read, ctrl), functools.partial(asm24_write, ctrl)
  return Node(load, unload, ctrl.bufs.alloc, ctrl.bufs.free, read, write)

def asm24_list() -> list[tuple[c.POINTER[libusb.struct_libusb_device], str]]: return USB3.list_devices(0xADD1, 1) + USB3.list_devices(0x3801, 1)

# what an os does for a gpu behind bridges. the 8051 has none: it runs this, and again after the gpu's reset

@uopfunc
def pci_setup(cfg:UOp, out:UOp, gpu_bus:int=4, mem_base:int=0x10000000, pref_mem_base:int=32 << 30) -> UOp: # out: address and size of each bar
  def bridge(dep:UOp, bus:UOp) -> UOp: # the config offsets are the gpu's: its bridges are on the buses below
    at = (bus - gpu_bus) * (1 << 24)
    # All 3 values must be written at the same time.
    dep = WCFG(dep, cfg, at + pci.PCI_PRIMARY_BUS, (bus.cast(dtypes.uint32) + 1) * 256 + (gpu_bus << 16), 4)

    dep = WCFG(dep, cfg, at + pci.PCI_MEMORY_BASE, (mem_base >> 16) & 0xffff, 2)
    dep = WCFG(dep, cfg, at + pci.PCI_MEMORY_LIMIT, 0xffff, 2)
    dep = WCFG(dep, cfg, at + pci.PCI_PREF_MEMORY_BASE, (pref_mem_base >> 16) & 0xffff, 2)
    dep = WCFG(dep, cfg, at + pci.PCI_PREF_MEMORY_LIMIT, 0xffff, 2)
    dep = WCFG(dep, cfg, at + pci.PCI_PREF_BASE_UPPER32, pref_mem_base >> 32, 4)
    dep = WCFG(dep, cfg, at + pci.PCI_PREF_LIMIT_UPPER32, 0xffffffff, 4)

    return WCFG(dep, cfg, at + pci.PCI_COMMAND, pci.PCI_COMMAND_IO | pci.PCI_COMMAND_MEMORY | pci.PCI_COMMAND_MASTER, 1)
  dep = host_for(cfg, gpu_bus, bridge)

  # resize bar 0: a bounded walk of the extended capabilities, it stays at 0 once it is over
  cap_ptr, top = (UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG) for _ in range(2))
  def ext_cap(dep:UOp, _) -> UOp:
    cap = cap_ptr.after(dep).index(0).load()
    dep, hdr = RCFG(dep, cfg, cap, 4)
    def resize(dep:UOp) -> UOp: # the largest size it supports: the top bit of the sizes
      dep, sizes = RCFG(dep, cfg, cap + 0x04, 4)
      dep, ctrl = RCFG(dep, cfg, cap + 0x08, 4)
      def bit(dep:UOp, i:UOp) -> UOp:
        return top.after(dep).index(0).store(top.after(dep).index(0).load() + (sizes >> 5 >> i).ne(0).cast(dtypes.uint32))
      dep = host_for(dep.after(top.after(dep).index(0).store(0)), 27, bit)
      return WCFG(dep, cfg, cap + 0x08, (ctrl & 0xffffe0ff) | (top.after(dep).index(0).load() << 8), 4)
    dep = UOp.cond(cap.ne(0) & (hdr & 0xffff).eq(pci.PCI_EXT_CAP_ID_REBAR), resize, dep)
    return cap_ptr.after(dep).index(0).store(cap.ne(0).where((hdr >> 20) & 0xffc, 0))
  dep = host_for(dep.after(cap_ptr.after(dep).index(0).store(0x100)), 48, ext_cap)

  # the bars: the next address of memory and of prefetchable memory, in 2 MB. the upper half of a 64 bit bar is skipped
  mem_space, skip = UOp.placeholder((2,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  bases = [mem_space.after(dep).index(i).store(base >> 21) for i, base in enumerate((mem_base, pref_mem_base))]
  dep = dep.after(*bases, skip.after(dep).index(0).store(0))
  def bar(dep:UOp, i:UOp) -> UOp:
    bar_off = i * 4 + pci.PCI_BASE_ADDRESS_0
    dep, val = RCFG(dep, cfg, bar_off, 4)
    bar_mem, bar_64 = ((val & pci.PCI_BASE_ADDRESS_MEM_PREFETCH) >> 3).cast(dtypes.int), (val & pci.PCI_BASE_ADDRESS_MEM_TYPE_64).ne(0)
    is_bar = (val & pci.PCI_BASE_ADDRESS_SPACE).eq(pci.PCI_BASE_ADDRESS_SPACE_MEMORY) & skip.after(dep).index(0).load().eq(0)
    def assign(dep:UOp) -> UOp:
      dep, lo = RCFG(WCFG(dep, cfg, bar_off, 0xffffffff, 4), cfg, bar_off, 4)
      dep, hi = RCFG(UOp.cond(bar_64, lambda dep: WCFG(dep, cfg, bar_off + 4, 0xffffffff, 4), dep), cfg, bar_off + 4, 4)

      # the size in two words: 64 bits are costly on a small host
      size_lo = ((lo & 0xfffffff0) ^ 0xffffffff) + 1
      size_hi = bar_64.where((hi ^ 0xffffffff) + size_lo.eq(0).cast(dtypes.uint32), 0)

      addr = mem_space.after(dep).index(bar_mem).load()
      dep = WCFG(dep, cfg, bar_off, addr << 21, 4)
      dep = UOp.cond(bar_64, lambda dep: WCFG(dep, cfg, bar_off + 4, addr >> 11, 4), dep)

      dep = dep.after(*[out.after(dep).index(i * 4 + j).store(word) for j, word in enumerate((addr << 21, addr >> 11, size_lo, size_hi))])
      return mem_space.after(dep).index(bar_mem).store(addr + (size_hi << 11) + (size_lo >> 21) + (size_lo & 0x1fffff).ne(0).cast(dtypes.uint32))
    dep = UOp.cond(is_bar, assign, dep)
    return skip.after(dep).index(0).store((is_bar & bar_64).cast(dtypes.uint32))
  dep = host_for(dep, 6, bar)

  return WCFG(dep, cfg, pci.PCI_COMMAND, pci.PCI_COMMAND_IO | pci.PCI_COMMAND_MEMORY | pci.PCI_COMMAND_MASTER, 1).sink()

def asm24_open(ctrl:ASM24) -> PCIDev: # the gpu of the controller: its config space is the firmware's pread and pwrite, at bus 4
  name, values = to_function_name(ctrl.device[4:]), {"cfg": struct.pack('<2q', 0, 4 << 24), "out": bytes(96)}
  bufs = {n: Buffer(ctrl.device, len(v), options=BufferSpec(nolru=True), initial_value=v) for n, v in values.items()}
  Compiled.link_bufs |= {to_name(name, n): b for n, b in bufs.items()}
  cfg, out = UOp.extern((2,), dtypes.int64, ctrl.device, to_name(name, "cfg")), UOp.extern((24,), dtypes.uint32, ctrl.device, to_name(name, "out"))
  def setup(dep:UOp) -> UOp: return pci_setup(cfg.after(dep), out)
  host_run(UOp.sink(setup(UOp(Ops.NOOP)), arg=KernelInfo("pci_open", optimized=True)).call())
  words = bufs["out"].host.view(fmt='Q')[:12]
  return pci_dev(name, cfg, {i: (addr, size) for i, (addr, size) in enumerate(zip(words[::2], words[1::2])) if size}, setup)

# *****************
# 1. placeholders

HALF, CHUNK, SLOT, STREAM = 0x40000, 0x40000 - 512, 0x4000, 1 << 20 # sram half, payload, slot, stream
HOST_SIZE = 64 + 2 * HALF # link, staging

def usb_host(dev:str) -> UOp: return UOp.extern((HOST_SIZE,), dtypes.uint8, host_of(), to_name(dev, "usb_host"))
def usb_link(dev:str) -> UOp: return usb_host(dev)[:48].bitcast(dtypes.uint64) # handle, context, prev chunks, two transfers, error state
def usb_stage(dev:str) -> UOp: return usb_host(dev)[64:64 + 2 * HALF]

def usb_go(dev:str) -> UOp: return UOp.extern((1,), dtypes.uint32, dev, "usb_go") # chunk + 1: read armed

def usb_asm24(dev:str) -> UOp: return UOp.extern((0x85000,), dtypes.uint8, dev, "usb_asm24") # sys, cq, sram
def usb_fence(dev:str) -> UOp: return usb_asm24(dev)[0x800:0x804].bitcast(dtypes.uint32) # gpu chunks done
def usb_cq(dev:str) -> UOp: return usb_asm24(dev)[0x100c:0x1010].bitcast(dtypes.uint32) # completion queue
def usb_sram(dev:str) -> UOp: return usb_asm24(dev)[0x5000:0x5000 + 2 * HALF]

# *****************
# 2. transfers

def usb_stack(dt:DType, *vals:UOp|int) -> UOp:
  return (r:=UOp.placeholder((len(vals) or 1,), dt, addrspace=AddrSpace.REG)).after(*[r.index(i).store(UOp.const(v, dt)) for i, v in enumerate(vals)])

def usb_fail(link:UOp, code:UOp) -> UOp: return link.index(UOp.const(5).valid(link.after(code).index(5).load().eq(0))).store(code.cast(dtypes.uint64))
def usb_ctrl(link:UOp, rtype:int, req:int, val:UOp|int, idx:UOp|int, data:UOp, n:UOp|int, timeout:int=1000) -> UOp:
  return usb_fail(link, ccall(libusb.libusb_control_transfer, link.index(0).load(), rtype, req, val, idx, data, n, timeout).minimum(0))
def usb_bulk(link:UOp, ep:int, data:UOp, n:UOp|int, timeout:int=1000) -> UOp: # shorter transfer fails
  rc = ccall(libusb.libusb_bulk_transfer, link.index(0).load(), ep, data, n, (got:=usb_stack(dtypes.int32, 0)).index(0), timeout)
  return usb_fail(link, rc.minimum(0).minimum(-got.after(rc).index(0).load().ne(n).cast(dtypes.int)))

@uopfunc
def usb_poke(link:UOp, addr:UOp, val:UOp) -> UOp: # a dword: 0xF5 runs the firmware's tlp, its args are addr, val, fmt and n
  return usb_ctrl(link, 0x40, 0xF5, 0x16, 0, usb_stack(dtypes.uint64, addr, val.cast(dtypes.uint64), 0x10F60).index(0), 19, 5000).sink()

# *****************
# 3. whose memory, and where it is

def is_host(b:UOp) -> bool: return any(d.split(":")[0] not in HCQ_DEVS for d in to_tuple(b.device))
def node_of(b:UOp) -> str: return d if (d:=to_tuple(b.device)[0]).startswith("CPU:") else host_of(d) # the 8051 that reaches it
def usb_addr(b:UOp, idx:UOp, dt:DType) -> UOp: return b.without_after.getaddr(node_of(b)) + idx.cast(dtypes.uint64) * dt.itemsize # of b[idx]
def usb_deps(b:UOp) -> tuple[UOp, ...]: # deps through views
  return (b.src[1:] if b.op is Ops.AFTER else ()) + (usb_deps(b.src[0]) if b.op in (Ops.BITCAST, Ops.SHRINK, Ops.AFTER) else ())

# *****************
# 4. copies

def usb_wire(size:UOp|int) -> UOp|int: return (size + 512 + SLOT - 1) // SLOT * SLOT # payload + sentinel block, slot aligned
def usb_sentinel(n:UOp) -> UOp: return ((n & 0xFFFFFF) | 0x51000000).cast(dtypes.uint32)
def usb_put(link:UOp, ptr:UOp, dt:DType, *vals:UOp|int) -> UOp: # store through a pointer
  return ccall(libc.memcpy, ptr, usb_stack(dt, *vals).after(link).index(0), dt.itemsize * len(vals))

@uopfunc
def usb_reap(link:UOp, xfer:UOp) -> UOp: # poll while pending (0xff), any other status but completed fails the link
  loop, slot = UOp.loop(next(UOp.unique_num), link), usb_stack(dtypes.uint32)
  events = ccall(libusb.libusb_handle_events_timeout, link.after(loop).index(1).load(), usb_stack(dtypes.uint64, 0, 0).index(0)) # zero timeout
  peeked = ccall(libc.memcpy, slot.after(events).index(0), xfer + 16, 4)
  ok = link.index(5).load().eq(0) & ((events >= 0) | events.eq(libusb.LIBUSB_ERROR_INTERRUPTED))
  return usb_fail(link, slot.after(events.backedge(loop, slot.after(peeked).index(0).load().eq(0xff) & ok)).index(0).load()).sink()

@uopfunc
def usb_drain(link:UOp, fence:UOp, need:UOp) -> UOp: # fence == need - 1 or need, mod 256
  loop, slot = UOp.loop(next(UOp.unique_num), link, start:=get_time_ms(link)), usb_stack(dtypes.uint32, 0)
  read = usb_ctrl(link.after(loop), 0xC0, 0xE4, fence, 0, slot.index(0), 1)
  def behind(dep:UOp) -> UOp: return ((need - slot.after(dep).index(0).load().cast(dtypes.uint64)) & 0xff) > 1
  done = read.backedge(loop, link.after(read).index(5).load().eq(0) & behind(read) & (get_time_ms(read) - start < 1000))
  return usb_fail(link.after(done), behind(done).cast(dtypes.int) * libusb.LIBUSB_ERROR_TIMEOUT).sink()

@uopfunc
def usb_begin(link:UOp, fence:UOp, prev:UOp) -> UOp: # previous batch drained, count restarts
  return usb_ctrl(link.after(usb_drain(link, fence, prev + 1)), 0x40, 0xE5, fence, 0, UOp.const(0, dtypes.uint64), 0).sink()

@uopfunc
def usb_send(link:UOp, table:UOp, i:UOp, run:UOp, fence:UOp, stage:UOp) -> UOp: # chunk i -> sram half i & 1
  addr, size = table.index(2 * i).load(), table.index(2 * i + 1).load().cast(dtypes.int)
  n, half, wire = (i + run).cast(dtypes.uint64), i & 1, usb_wire(size)
  xfer, end = link.index(3 + half).load(), (half + 1) * HALF

  # host half free: fill it
  reaped = usb_reap(link, xfer)
  copied = ccall(libc.memcpy, stage.after(reaped).index(end - wire), addr, size.cast(dtypes.uint64))
  sealed = stage.after(copied).bitcast(dtypes.uint32).index(end // 4 - 1).store(usb_sentinel(n))

  # sram half free: arm, submit
  drained = usb_drain(link.after(sealed), fence, n)
  armed = usb_ctrl(link.after(drained), 0x40, 0xF2, wire // 512, ((end - wire) // SLOT) | (wire // SLOT << 8), UOp.const(0, dtypes.uint64), 0)
  status = usb_put(link.after(armed), xfer + 16, dtypes.uint32, 0xff, wire)
  buffer = usb_put(link.after(armed), xfer + 48, dtypes.uint64, stage.getaddr("CPU") + (end - wire).cast(dtypes.uint64))
  ret = ccall(libusb.libusb_submit_transfer, link.after(status, buffer).index(3 + half).load()) # read after the fields
  return usb_fail(link, ret.minimum(0)).sink()

@uopfunc
def usb_recv(link:UOp, table:UOp, i:UOp, run:UOp, go:UOp, stage:UOp) -> UOp: # chunk i <- both halves
  addr, size = table.index(2 * i).load(), table.index(2 * i + 1).load().cast(dtypes.int)
  first, second = size.minimum(CHUNK), (size - CHUNK).maximum(0) # bytes per half
  wire = (size + (second > 0).cast(dtypes.int) * 512 + 511) // 512 * 512 # the gap block is read too

  # arm, let the gpu copy, receive
  armed = usb_ctrl(link, 0x40, 0xF2, (wire // 512) | 0x8000, (wire + SLOT - 1) // SLOT << 8, UOp.const(0, dtypes.uint64), 0)
  released = usb_poke(link.after(armed), go, (i + run + 1).cast(dtypes.uint32))
  received = usb_bulk(link.after(released), 0x81, stage.index(0), wire)
  lower = ccall(libc.memcpy, addr, stage.after(received).index(0), first.cast(dtypes.uint64))
  return ccall(libc.memcpy, addr + CHUNK, stage.after(lower).index(HALF), second.cast(dtypes.uint64)).sink()

# *****************
# 5. batch and encode

def is_staged(call:UOp, dev:str) -> bool: return call.op is Ops.CALL and len(call.src) == 10 and call.src[5] is usb_fence(dev)
def usb_hostaddr(host:UOp, dev:str) -> UOp:
  base, boff = host.buffer_view
  return base.bitcast(dtypes.uint8)[boff:boff + host.nbytes()].getaddr(dev)

def chunks(nbytes:int, chunk_sz:int) -> list[tuple[UOp|int, int]]: # (index, bytes): full chunks as one range, then the tail
  full, tail = divmod(nbytes, chunk_sz) # no one-trip loops
  return ([(UOp.range(full, next(UOp.unique_num), dtype=dtypes.int) if full > 1 else 0, chunk_sz)] if full else []) + ([(full, tail)] if tail else [])

def usb_table(hosts:list[tuple[UOp, int]], n:int, win:int, dev:str) -> UOp: # [address, bytes] per chunk
  rows = [(16 * (k + r) + o, w) for host, k in hosts for r, nb in chunks(host.nbytes(), win)
          for o, w in ((0, usb_hostaddr(host, dev) + UOp.const(r, dtypes.uint64) * win), (8, UOp.const(nb, dtypes.uint64)))]
  return patch(UOp.alloc((2 * n,), dtypes.uint64, device=host_of(), name="usb_table"), rows)

@functools.cache
def usb_copy_kernel(dev:str, cin:bool) -> UOp:
  vram, sram = UOp.param(0, dtypes.uint8, 1 << 40, dev), UOp.param(1, dtypes.uint8, 2 * HALF, dev, volatile=True)
  flag, cq, fence = (UOp.param(i, dtypes.uint32, k, dev, volatile=True) for i, k in ((2, 2 * HALF // 4 if cin else 1), (3, 1), (4, 1)))
  size, first, run = (UOp.param(i, dtypes.uint64, addrspace=AddrSpace.ALU) for i in (5, 6, 7))
  t, win = UOp.range(1024, 0, AxisType.LOCAL), CHUNK if cin else 2 * CHUNK
  r = UOp.range(ceildiv(size, win), 1, dtype=dtypes.uint64)
  off, n, lane0 = r * win, first + r, t.eq(0)
  nb, end = (size - off).minimum(win), (((n - run) & 1) + 1) * HALF

  # copyin: wait sentinel, copy, release. copyout: wait go, fill, signal
  pos = end // 4 - 1 if cin else UOp.const(0, dtypes.uint64)
  x = flag.after(r, loop:=UOp.loop(2)).index(pos.valid(lane0)).load()
  ready = x.backedge(loop, lane0 & (x.ne(usb_sentinel(n)) if cin else x < (n + 1).cast(dtypes.uint32))).barrier(arg="system").barrier()
  if not cin: ready = flag.after(ready).index(pos.valid(lane0)).store(0).barrier(arg="system").barrier()

  def copy(dt:DType, b:UOp, dep:UOp) -> UOp:
    so = end - usb_wire(nb) + b if cin else b + (b >= CHUNK).cast(dtypes.uint64) * (HALF - CHUNK)
    v = vram.bitcast(dt).after(dep).index(((off + b) // dt.itemsize).valid(b + dt.itemsize <= nb))
    s = sram.bitcast(dt).after(dep).index((so // dt.itemsize).valid(b + dt.itemsize <= nb))
    return v.store(s.load()) if cin else s.store(v.load())
  j = UOp.range(ceildiv(win, 8 * 1024), 3, dtype=dtypes.uint64)
  words = copy(dtypes.uint64, (j * 1024 + t.cast(dtypes.uint64)) * 8, ready).end(j)
  copied = copy(dtypes.uint8, nb // 8 * 8 + t.cast(dtypes.uint64), words).barrier(arg="system").barrier()

  acked = (flag if cin else cq).after(copied).index(pos.valid(lane0)).store(0).barrier(arg="system")
  done = fence.after(acked).index(UOp.const(0).valid(lane0)).store((n + 1).cast(dtypes.uint32))
  return done.barrier(arg="system").barrier().end(r, t).sink(arg=KernelInfo("usb_copyin" if cin else "usb_copyout", opts_to_apply=()))

def usb_copy(dst:UOp, src:UOp) -> UOp|None:
  vram, host = (dst, src) if (cin:=is_host(src)) else (src, dst)
  if is_host(dst) == cin or not is_iface_usb(dev:=vram.device): return None
  return usb_copy_kernel(dev, cin).call(vram.bitcast(dtypes.uint8), sram:=usb_sram(dev), sram.bitcast(dtypes.uint32) if cin else usb_go(dev),
    usb_cq(dev), usb_fence(dev), UOp.const(host.nbytes(), dtypes.uint64), zero:=UOp.const(0, dtypes.uint64), zero, host)

def usb_copy_rewriter(s:UOp, host_sides:list[Callable[[UOp], UOp]]) -> UOp|None:
  call, lin = s.without_after, s.without_after.body
  if not is_iface_usb(dev:=call.src[1].device) or not (copies:=[c for c in lin.src if is_staged(c, dev)]): return None

  # a run: one direction, one table
  runs, nums, n = list[tuple[bool, int, UOp, int]](), list[tuple[int, int]](), 0
  for cin, grp in itertools.groupby(copies, key=lambda call: call.src[3] is not usb_go(dev)):
    hosts, k, win = list[tuple[UOp, int]](), 0, CHUNK if cin else 2 * CHUNK # (host view, first chunk)
    for host in (call.src[-1] for call in grp): nums, hosts, k = nums + [(n + k, n)], hosts + [(host, k)], k + ceildiv(host.nbytes(), win)
    runs, n = runs + [(cin, n, usb_table(hosts, k, win, dev), k)], n + k

  # gpu side
  bound = (c.replace(src=c.src[:7] + tuple(UOp.const(x, dtypes.uint64) for x in num)) for c, num in zip(copies, nums))
  s = call.replace(src=(lin.replace(src=tuple(next(bound) if is_staged(c, dev) else c for c in lin.src)), call.src[1])).after(*s.src[1:])

  # host side, after the 8051's program
  def host_side(dep:UOp) -> UOp:
    link, fence = usb_link(dev).after(dep), usb_fence(dev).getaddr(host_of(dev))
    done = usb_begin(link, fence, link.index(2).load())
    for cin, run, table, k in runs:
      if run: done = usb_drain(link.after(done), fence, UOp.const(run + 1, dtypes.uint64)) # a run uses both halves
      live = UOp.range(link.after(done).index(5).load().eq(0).cast(dtypes.int), next(UOp.unique_num), dtype=dtypes.int) # no trips once failed
      loop, at = UOp.loop(next(UOp.unique_num), link, live), usb_stack(dtypes.int, 0)
      i, word = at.after(loop).index(0).load(), fence if cin else usb_go(dev).getaddr(host_of(dev))
      sent = (usb_send if cin else usb_recv)(link.after(loop), table, i, UOp.const(run, dtypes.int), word, usb_stage(dev))
      done = at.after(sent).index(0).store(i + 1).backedge(loop, (i + 1 < k) & link.after(sent).index(5).load().eq(0)).end(live)
    return link.after(done).index(2).store(UOp.const(n, dtypes.uint64))
  host_sides.append(host_side)
  return s

Compiled.pm_prep = PatternMatcher([(UPat(Ops.STORE).call(UPat(name="dst"), UPat(name="src")), usb_copy)]) + Compiled.pm_prep

# *****************
# 6. the 8051: a host of the gpu. the cpu loads its programs and runs them with 0xF5, they reach the gpu with the tlp engine

def is_node(dev:str) -> bool: return dev.startswith("CPU:usb:")

def tlp_addr(b:UOp, idx:UOp, dt:DType) -> UOp: # a constant offset goes in the address arg: batches share their program
  return (b.shrink(((idx.arg, idx.arg + 1),)).getaddr(node_of(b)) if idx.op is Ops.CONST else usb_addr(b, idx, dt)).after(*usb_deps(b))

def tlp_store(b:UOp, idx:UOp, v:UOp) -> UOp: # dword by dword
  if idx.op is Ops.STACK:
    stored = tlp_store(b, idx.src[0], v.src[0])
    for i, w in zip(idx.src[1:], v.src[1:]): stored = tlp_store(b.after(stored), i, w)
    return stored
  return UOp.native(f"tlp_w{v.dtype.itemsize}").call(tlp_addr(b, idx, v.dtype), v)

def on_pcie(b:UOp) -> bool: # a usb gpu's memory, or the memory of the 8051's that is volatile: what python mapped of the gpu
  if (p:=b.storage_base).op not in (Ops.PARAM, Ops.ALLOC, Ops.EXTERN) or p.device is None: return False
  return is_iface_usb(p.device) or (p.op is not Ops.ALLOC and is_node(p.device) and p.arg.volatile)

def pcie_dst(dst:UOp) -> UOp: return usb_addr(b:=dst.src[0], dst.src[1], b.dtype).after(*usb_deps(b))

Compiled.pm_lower += PatternMatcher([ # a program on the 8051 reaches the gpu with its libc's tlp calls. the rest of the libc has the cpu's names
  (UPat.native("memcpy").call(UPat.var("dst"), UPat.var("src"), UPat.var("n")), lambda dst, src, n:
   UOp.native("tlp_copy").call(pcie_dst(dst), src, n) if on_pcie(dst.src[0]) else None),
  (UPat.native("memset").call(UPat.var("dst"), UPat.const(0).or_casted(), UPat.var("n")), lambda dst, n:
   UOp.native("tlp_zero").call(pcie_dst(dst), n) if on_pcie(dst.src[0]) else None),
  (UPat.var("b").index(UPat.var("idx")).store(UPat.var("v")), lambda b, idx, v: tlp_store(b, idx, v) if on_pcie(b) else None),
  (UPat.var("b").index(UPat.var("idx")).load(name="ld"), lambda b, idx, ld:
   UOp.native(f"tlp_r{ld.dtype.itemsize}", dtype=ld.dtype).call(tlp_addr(b, idx, ld.dtype)) if on_pcie(b) else None),
])

def is_linked(b:UOp, node:str) -> bool: return b.op is Ops.EXTERN and b.arg.name is not None and b.device == node # a buffer of the link on the 8051

def bare(a:UOp) -> UOp: # a view without its deps: the call keeps them
  a = a.without_after
  return a if a.op is Ops.EXTERN else a.replace(src=(bare(a.src[0]), *a.src[1:]))

def link_args(ctx:str, call:UOp) -> UOp|None: # a function has the 8051's buffers of the link, and their addresses, in its body: not in its args
  args = {i: bare(a) for i, a in enumerate(call.src[1:]) if is_linked((a.src[0] if a.without_after.op is Ops.GETADDR else a).storage_base, ctx)}
  params = {u: args[u.arg.slot] for u in call.body.toposort() if u.op is Ops.PARAM and u.arg.slot in args}
  return call.replace(src=(call.body.substitute(params), *call.src[1:])) if params else None

def symbol(code:str) -> UOp: return UOp.native(code, dtype=dtypes.uint64, fmt=True).call(inline=True) # an L_ symbol: the 8051's linker resolves it

def link_addr(ctx:str, x:UOp) -> UOp|None: # the address of a buffer of the link on a device is in a cell
  if not is_linked((view:=x.src[0].buffer_view)[0], ctx): return None
  return symbol(f"(*(__xdata unsigned long long*)L_{view[0].arg.name}__{to_tuple(x.arg)[0].encode().hex()}+{view[1]}ull)")

pm_link = PatternMatcher([ # top down: the calls first, then what is left of the buffers of the link is natives
  # a divide is 2 ms on the 8051: its libc has the ms
  (UPat.sink(arg=KernelInfo("do_get_time_ms")).call(UPat.var("ms")), lambda ctx, ms: UOp.native("get_time_ms").call(ms.index(0))),
  (UPat(Ops.CALL, src=(UPat(Ops.SINK),), allow_any_len=True, name="call"), link_args),
  (UPat(Ops.GETADDR, name="x"), link_addr),
  (UPat(Ops.EXTERN, name="x"), lambda ctx, x: UOp(Ops.REFPARAM, src=(x.src[0], symbol(f"L_{x.arg.name}")), arg=x.arg) if is_linked(x, ctx) else None),
])

pm_usb_bind = PatternMatcher([(UPat.sink().call(UPat(Ops.PARAM)).after(allow_any_len=True, name="s"), lambda ctx, s: usb_copy_rewriter(s, ctx))])

def asm24_submit(s:UOp, q:UOp) -> UOp|None: # a batch on the 8051 is its program, the cpu runs it and then moves the copies' bytes
  if not is_node(q.device): return None

  # the copies are bound in the program, their host sides run here after it
  host_sides:list[Callable[[UOp], UOp]] = []
  inner = (call:=s.body.src[0]).replace(src=(graph_rewrite(call.body, pm_usb_bind, ctx=host_sides, walk=True, name="usb copies"), *call.src[1:]))

  # the program, its args are a request in cpu memory
  call, link_patches = (line:=unwrap(lower_call(inner))).without_after, line.src[1:] if line.op is Ops.AFTER else ()
  call = graph_rewrite(call, PatternMatcher([]), ctx=q.device, bpm=pm_link, enter_calls=True, name="link")
  prg = to_program(call.body, Device.renderer_for(q.device, True))
  args = layout_args(get_call_kernel_args(call, prg, (q.device,)))
  req = UOp.alloc((size:=max((o + w.dtype.itemsize for o, w in args), default=1),), dtypes.uint8, device=host_of(q.device), name="asm24_args")

  # 0xF5 runs it on the 8051. the firmware has room for 512 bytes of args: more are in a buffer of the 8051, loaded 512 bytes a transfer
  fxn, req = UOp(Ops.GETADDR, src=(prg,), arg=q.device), patch(req.after(*link_patches), args, bytes(size))
  at = UOp.alloc((size,), dtypes.uint8, device=q.device, name="asm24_args").getaddr(q.device) if size > 512 else 0
  loads = [usb_ctrl(usb_link(q.device), 0x40, 0xF4, at + off, 0, req.index(off), min(512, size - off), 5000) for off in range(512, size, 512)]
  done = usb_ctrl(usb_link(q.device).after(*loads), 0x40, 0xF5, fxn, at, req.index(0), min(size, 512), 30000) # it acks once the program is done
  for host_side in host_sides: done = host_side(done)
  return done.sink()

Compiled.pm_encode = PatternMatcher([(UPat.sink(arg=KernelInfo("cpu_compute_submit")).call(UPat(name="q"), name="s"), asm24_submit)]) \
  + Compiled.pm_encode

# *****************
# 7. the gpu's side: its placeholders, and their reset

def usb_reset(dev):
  host = dev.iface.usb.link
  for buf, off, n in ((dev.iface.ctrl, 0x800, 4), (dev.iface.ctrl, 0x5000, 0x80000), (host, 16, 8)): buf.host.view(off, n)[:] = bytes(n)
  for t in map(libusb.struct_libusb_transfer.from_address, host.host.view(fmt='Q')[3:5]): t.status = 0xff * (t.status == 0xff)

def setup_usb_rules(dev): # placeholders the gpu owns
  xfers = [libusb.libusb_alloc_transfer(0).contents for _ in range(2)]
  for t in xfers: t.dev_handle, t.endpoint, t.type, t.timeout = dev.iface.usb.usb.handle, 0x02, libusb.LIBUSB_TRANSFER_TYPE_BULK, 10000
  host = dev.iface.usb.link
  host.host.view(24, 16)[:] = struct.pack('2Q', *map(ctypes.addressof, xfers))
  go = Buffer(dev.device, 4, options=BufferSpec(uncached=True, cpu_access=True, nolru=True), initial_value=bytes(4), allocator=dev.allocator)
  Compiled.link_bufs |= {to_name(dev.device, n): b for n, b in (("usb_host", host), ("usb_go", go), ("usb_asm24", dev.iface.ctrl))}
  dev.error_state = host.view(8, 40) # the link's error word
