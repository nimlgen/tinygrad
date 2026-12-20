import socket, struct, functools
from dataclasses import dataclass, field
from tinygrad.helpers import unwrap, to_name, round_up, getenv
from tinygrad.device import Device, Compiled, Buffer, BufferSpec, Node, host_of
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo
from tinygrad.runtime.autogen import libc
from tinygrad.runtime.support.elf import jit_loader
from tinygrad.codegen import to_program
from tinygrad.codegen.hcq2 import ccall, patch, layout_args, get_call_kernel_args
from tinygrad.codegen.compile import lower_call
from tinygrad.engine.realize import get_runtime

# *** a node of extra/remote/serve2.py. it sends its link on connect and after each turn: a function and its six args, then what they point at

CONN, SIZE, CODE, DLSYM, RET, WORDS = 0, 1, 2, 3, 4, 8
CALL, TURN, CODE_SIZE = 7 * 8, 1 << 20, 1 << 24 # the start of the node's code is the turn's, programs load above it

@dataclass
class Serve:
  sock: socket.socket
  link: tuple[int, ...]
  posted: Buffer # the turns nobody read the link of yet: the cpu's programs post them too
  syms: dict[str, int] = field(default_factory=dict)
  loaded: int = TURN

def serve_recv(node:Serve, n:int) -> bytes:
  if len(data:=node.sock.recv(n, socket.MSG_WAITALL)) != n: raise ConnectionError("the node closed the connection")
  return data

def serve_turn(node:Serve, fn:int|str, *args:int, data:bytes=b"", tail:bytes=b"", reply:int|None=0) -> tuple[int, bytes]:
  # data is at CODE + CALL for the call, the call itself reads the tail and sends the reply. reply None: nobody waits for it
  words = [serve_sym(node, fn) if isinstance(fn, str) else fn, *args, *[0] * (6 - len(args))]
  turn = struct.pack("<7Q", *[w & 0xffffffffffffffff for w in words]) + data
  node.sock.sendall(struct.pack("<Q", len(turn)) + turn + tail)
  posted = node.posted.host.view(fmt='Q')
  if reply is None: posted[0] += 1
  if reply is None: return 0, b""
  serve_recv(node, WORDS * 8 * posted[0])
  posted[0], out = 0, serve_recv(node, reply)
  return struct.unpack_from("<Q", serve_recv(node, WORDS * 8), RET * 8)[0], out

def serve_sym(node:Serve, name:str) -> int: # the node's libc, by its dlsym
  if name not in node.syms: node.syms[name] = serve_turn(node, node.link[DLSYM], 0, node.link[CODE] + CALL, data=name.encode() + b"\0")[0]
  return node.syms[name]

def serve_read(node:Serve, addr:int, n:int) -> bytes: return serve_turn(node, "send", node.link[CONN], addr, n, 0, reply=n)[1]
def serve_write(node:Serve, addr:int, data:bytes):
  serve_turn(node, "recv", node.link[CONN], addr, len(data), socket.MSG_WAITALL, tail=bytes(data), reply=None)

def serve_alloc(node:Serve, size:int) -> int: # linux: shared, anonymous, populated and locked, for a gpu to map
  addr, _ = serve_turn(node, "mmap", 0, round_up(size, 0x1000), 0x3, 0x1 | 0x20 | 0x8000 | 0x2000, -1, 0)
  if addr == 0xffffffffffffffff: raise MemoryError(f"the node failed to map {size} bytes")
  return addr
def serve_free(node:Serve, addr:int, size:int): serve_turn(node, "munmap", addr, round_up(size, 0x1000), reply=None)

def serve_load(node:Serve, lib:bytes, name:str, links:tuple[tuple[str, int], ...]) -> int:
  image = jit_loader(lib, base=(addr:=node.link[CODE] + node.loaded), link_syms=lambda sym: dict(links).get(sym) or serve_sym(node, sym))
  if node.loaded + len(image) > CODE_SIZE: raise MemoryError(f"the node's code is full: {name} is {len(image)} bytes")
  serve_write(node, addr, image)
  node.loaded = round_up(node.loaded + len(image), 16)
  return addr
def serve_unload(node:Serve): node.loaded = TURN

@functools.cache
def serve_connect(device:str) -> Node: # CPU:<host>:<port>
  sock = socket.create_connection((device.split(":")[1], int(device.split(":")[2])), timeout=getenv("REMOTE_TIMEOUT", 60))
  sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
  node = Serve(sock, (), Buffer(host_of(), 8, options=BufferSpec(nolru=True), initial_value=bytes(8)))
  node.link = struct.unpack(f"<{WORDS}Q", serve_recv(node, WORDS * 8))
  Compiled.link_bufs |= {to_name(device, "node_sock"): sock.fileno(), to_name(device, "node_args"): node.link[CODE] + CALL}
  Compiled.link_bufs[to_name(device, "node_posted")] = node.posted
  return Node(*(functools.partial(fn, node) for fn in (serve_load, serve_unload, serve_alloc, serve_free, serve_read, serve_write)))

def serve_submit(s:UOp, q:UOp) -> UOp: # a batch on a node is its program there: the cpu posts the turn that calls it, its args follow
  call, link_patches = (line:=unwrap(lower_call(s.body.src[0]))).without_after, line.src[1:] if line.op is Ops.AFTER else ()
  prg = to_program(call.body, Device.renderer_for(q.device, True))
  args = layout_args(get_call_kernel_args(call, prg, (q.device,)), 8 + CALL)
  size = max([o + w.dtype.itemsize for o, w in args], default=8 + CALL)
  sock, argp = (UOp.extern((), dt, None, to_name(q.device, n)) for n, dt in (("node_sock", dtypes.int32), ("node_args", dtypes.uint64)))
  posted = UOp.extern((1,), dtypes.uint64, host_of(q.device), to_name(q.device, "node_posted"))
  turn = UOp.alloc((size,), dtypes.uint8, device=host_of(q.device), name="node_turn").after(*link_patches)
  turn = patch(turn, [(8, UOp(Ops.GETADDR, src=(prg,), arg=q.device)), (16, argp), *args], struct.pack("<Q", size - 8).ljust(size, b"\0"))
  sent = ccall(libc.write, sock, turn.index(0), UOp.const(size, dtypes.uint64))
  return posted.index(0).store(posted.after(sent).index(0).load() + 1).sink()

Compiled.pm_encode += PatternMatcher([(UPat.sink(arg=KernelInfo("cpu_compute_submit")).call(UPat(name="q"), name="s"), serve_submit)])
Compiled.pm_link += PatternMatcher([(UPat(Ops.GETADDR, src=(UPat(Ops.PROGRAM, name="prg"),), name="g"),
                                     lambda g, prg: UOp.const(get_runtime(g.arg, prg).fxn, dtypes.uint64))])
