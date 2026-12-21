import socket, struct, functools
from dataclasses import dataclass
from tinygrad.helpers import unwrap, to_name, round_up, getenv
from tinygrad.device import Device, Compiled, Node, host_of
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo
from tinygrad.runtime.autogen import libc
from tinygrad.runtime.support.elf import jit_loader
from tinygrad.runtime.support.memory import TLSFAllocator
from tinygrad.codegen import to_program
from tinygrad.codegen.hcq2 import ccall, patch, layout_args, get_call_kernel_args
from tinygrad.codegen.compile import lower_call
from tinygrad.engine.realize import get_runtime

# *** a node of extra/remote/serve2.py. it sends its link once, then every turn is a call: a function and its six args, then what they point at

CONN, SIZE, CODE, DLSYM, MEM, SEND, WORDS = 0, 1, 2, 3, 4, 5, 8
CALL, TURN, CODE_SIZE, MEM_SIZE = 7 * 8, 1 << 20, 1 << 24, 1 << 36 # the start of the node's code is the turns', programs load above it
RET = TURN - 8 # what the last call returned, in the node's code

@dataclass
class Serve:
  sock: socket.socket
  link: tuple[int, ...]
  syms: dict[str, int]
  loaded: int = TURN

def serve_turn(node:Serve, fn:str, *args:int, data:bytes=b"", tail:bytes=b"", reply:int=0) -> bytes:
  # data is at CODE + CALL for the call, the call itself reads the tail and sends the reply: nothing else comes back
  turn = struct.pack("<7Q", serve_sym(node, fn), *args, *[0] * (6 - len(args))) + data
  node.sock.sendall(struct.pack("<Q", len(turn)) + turn)
  if tail: node.sock.sendall(tail)
  if len(got:=node.sock.recv(reply, socket.MSG_WAITALL)) != reply: raise ConnectionError("the node closed the connection")
  return got

def serve_sym(node:Serve, name:str) -> int: # the node's libc, by its dlsym
  if name not in node.syms:
    serve_turn(node, "dlsym", 0, node.link[CODE] + CALL, data=name.encode() + b"\0")
    node.syms[name] = struct.unpack("<Q", serve_read(node, node.link[CODE] + RET, 8))[0]
  return node.syms[name]

def serve_read(node:Serve, addr:int, n:int) -> bytes: return serve_turn(node, "send", node.link[CONN], addr, n, 0, reply=n)
def serve_write(node:Serve, addr:int, data:bytes):
  # a word rides in the turn and is one store: a recv to a register is the kernel's copy, a byte at a time
  if len(data) <= 8: serve_turn(node, "memcpy", addr, node.link[CODE] + CALL, len(data), data=data)
  else: serve_turn(node, "recv", node.link[CONN], addr, len(data), 0x100, tail=data) # the node is linux: its MSG_WAITALL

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
  sock.settimeout(None) # a recv waits for all of it
  link = struct.unpack(f"<{WORDS}Q", sock.recv(WORDS * 8, socket.MSG_WAITALL))
  node = Serve(sock, link, {"dlsym": link[DLSYM], "send": link[SEND]})
  Compiled.link_bufs |= {to_name(device, "node_sock"): sock.fileno(), to_name(device, "node_args"): link[CODE] + CALL}
  load, unload = functools.partial(serve_load, node), functools.partial(serve_unload, node)
  read, write = functools.partial(serve_read, node), functools.partial(serve_write, node)
  mem = TLSFAllocator(MEM_SIZE, base=link[MEM], block_size=0x1000) # the node maps it, this side says who has what: whole pages, a gpu maps them
  return Node(load, unload, lambda size: mem.alloc(round_up(size, 0x1000), 0x1000), mem.free, read, write)

def serve_submit(s:UOp, q:UOp) -> UOp: # a batch on a node is its program there: the cpu posts the turn that calls it, its args follow
  call, link_patches = (line:=unwrap(lower_call(s.body.src[0]))).without_after, line.src[1:] if line.op is Ops.AFTER else ()
  prg = to_program(call.body, Device.renderer_for(q.device, True))
  args = layout_args(get_call_kernel_args(call, prg, (q.device,)), 8 + CALL)
  size = max([o + w.dtype.itemsize for o, w in args], default=8 + CALL)
  sock, argp = (UOp.extern((), dt, None, to_name(q.device, n)) for n, dt in (("node_sock", dtypes.int32), ("node_args", dtypes.uint64)))
  turn = UOp.alloc((size,), dtypes.uint8, device=host_of(q.device), name="node_turn").after(*link_patches)
  turn = patch(turn, [(8, UOp(Ops.GETADDR, src=(prg,), arg=q.device)), (16, argp), *args], struct.pack("<Q", size - 8).ljust(size, b"\0"))
  return ccall(libc.write, sock, turn.index(0), UOp.const(size, dtypes.uint64)).sink()

Compiled.pm_encode += PatternMatcher([(UPat.sink(arg=KernelInfo("cpu_compute_submit")).call(UPat(name="q"), name="s"), serve_submit)])
Compiled.pm_link += PatternMatcher([(UPat(Ops.GETADDR, src=(UPat(Ops.PROGRAM, name="prg"),), name="g"),
                                     lambda g, prg: UOp.const(get_runtime(g.arg, prg).fxn, dtypes.uint64))])
