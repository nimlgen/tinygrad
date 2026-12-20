#!/usr/bin/env python3
import sys, signal, socket, struct, mmap, ctypes, platform, dataclasses
from typing import Callable
from tinygrad.runtime.autogen import libc
from tinygrad.device import Buffer, BufferSpec, Compiled
from tinygrad.helpers import unwrap
from tinygrad.uop.ops import UOp, Ops, KernelInfo, uopfunc
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.engine.realize import run_linear, link_linear
from tinygrad.codegen.compile import lower_and_compile, lower_call
from tinygrad.codegen.hcq2 import HCQInfo, ccall
from tinygrad.runtime.support.remote import CONN, SIZE, CODE, DLSYM, MEM, SEND, WORDS, CALL, RET, CODE_SIZE, MEM_SIZE

# *** the link: what a user needs to know of the node, sent on connect

ONES = (1 << 64) - 1

Compiled.link_bufs["serve_link"] = Buffer("CPU", WORDS * 8, options=BufferSpec(nolru=True), preallocate=True)
serve_link = UOp.extern((WORDS,), dtypes.uint64, None, "serve_link")

def blob(data:bytes) -> UOp: return UOp(Ops.BINARY, arg=data).index(0)
def when(link:UOp, cond:UOp, effect:Callable[..., UOp], *args) -> UOp:
  live = UOp.range(cond.cast(dtypes.int), next(UOp.unique_num), dtype=dtypes.int)
  return link.after(UOp(Ops.NOOP).after(effect(link.after(live), *args)).end(live))

# *** linux: libc sockets, an executable mapping, dlsym

LIBC_DLSYM, SYS_BIND = libc.dll.bind(ctypes.c_void_p)(libc.dll.dlsym), {"x86_64": 49, "aarch64": 200}[platform.machine()]

def c_listen(port:int) -> UOp:
  fd = ccall(libc.dll.socket, socket.AF_INET, socket.SOCK_STREAM, 0)
  for level, opt in ((socket.SOL_SOCKET, socket.SO_REUSEADDR), (socket.IPPROTO_TCP, socket.TCP_NODELAY)):
    fd = fd.after(ccall(libc.dll.setsockopt, fd, level, opt, blob(struct.pack("<i", 1)), 4))
  address = struct.pack("<H", socket.AF_INET) + struct.pack(">H12x", port)
  bound = ccall(libc.syscall, SYS_BIND, fd, blob(address), len(address))
  return (bound | ccall(libc.dll.listen, fd.after(bound), 1)).eq(0).where(fd, -1)
def c_accept(listener:UOp) -> UOp: return ccall(libc.dll.accept, listener, 0, 0).cast(dtypes.uint64)
def c_recv(conn:UOp, buf:UOp, size:UOp|int) -> UOp: return ccall(libc.dll.recv, conn.cast(dtypes.int), buf, size, socket.MSG_WAITALL)
def c_send(conn:UOp, buf:UOp, size:UOp|int) -> UOp: return ccall(libc.dll.send, conn.cast(dtypes.int), buf, size, socket.MSG_NOSIGNAL)
def c_close(conn:UOp) -> UOp: return ccall(libc.close, conn.cast(dtypes.int))
def c_code(size:int) -> UOp:
  return ccall(libc.mmap, 0, size, mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
def c_memory(size:int) -> UOp: # the memory its users allocate from: none of it is there before it is touched
  flags = mmap.MAP_SHARED | mmap.MAP_ANONYMOUS | 0x4000 # MAP_NORESERVE
  return ccall(libc.mmap, 0, UOp.const(size, dtypes.uint64), mmap.PROT_READ | mmap.PROT_WRITE, flags, -1, 0)
def c_dlsym(name:bytes) -> UOp: return ccall(LIBC_DLSYM, 0, blob(name + b"\0"))

@dataclasses.dataclass(frozen=True)
class Node:
  listen: Callable[[int], UOp] = c_listen
  accept: Callable[[UOp], UOp] = c_accept
  recv: Callable[[UOp, UOp, UOp|int], UOp] = c_recv
  send: Callable[[UOp, UOp, UOp|int], UOp] = c_send
  close: Callable[[UOp], UOp] = c_close
  code: Callable[[int], UOp] = c_code
  memory: Callable[[int], UOp] = c_memory
  dlsym: Callable[[bytes], UOp] = c_dlsym

# *** a turn: a size, that many bytes. they start with a function and its six args, what it returns is at RET. it answers, or nobody does

def next_user(link:UOp, node:Node, listener:UOp) -> UOp:
  closed = node.close(link[CONN].load())
  link = link.after(link[CONN].store(node.accept(listener.after(closed))))
  return node.send(link[CONN].load(), link[0], WORDS * 8)

def call(link:UOp, code:UOp) -> UOp:
  words = UOp.placeholder((CALL // 8,), dtypes.uint64, addrspace=AddrSpace.REG)
  words = words.after(ccall(libc.memcpy, words.after(link).index(0), code, CALL))
  ret = words.index(0).store(UOp.native(None, dtype=dtypes.uint64).call(*[words.index(i).load() for i in range(CALL // 8)]))
  return ccall(libc.memcpy, code + RET, words.after(ret).index(0), 8)
def run(link:UOp, node:Node, code:UOp) -> UOp:
  loaded = node.recv(link[CONN].load(), code, link[SIZE].load())
  return when(link, loaded.cast(dtypes.uint64).eq(link[SIZE]), call, code)

@uopfunc
def serve(link:UOp, node:Node, port:int) -> UOp:
  listener, code = node.listen(port), node.code(CODE_SIZE)
  syms = [link[word].store(node.dlsym(name)) for word, name in ((DLSYM, b"dlsym"), (SEND, b"send"))]
  link = link.after(link[CONN].store(ONES), link[CODE].store(code), link[MEM].store(node.memory(MEM_SIZE)), *syms)
  turns = UOp.loop(next(UOp.unique_num), link)
  asked = node.recv(link.after(turns)[CONN].load(), link[SIZE], 8)
  link = link.after(asked)
  sized = asked.eq(8) & link[SIZE].ne(0) & (link[SIZE] <= CODE_SIZE)
  link = when(link, sized, run, node, code)
  link = when(link, sized.logical_not(), next_user, node, listener)
  return link.backedge(turns, link[CONN].ne(ONES)).sink()

if __name__ == "__main__":
  for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, signal.SIG_DFL)
  program = serve(serve_link, Node(), int(sys.argv[1]) if len(sys.argv) > 1 else 6667)
  launch = UOp.sink(program, arg=KernelInfo("run_serve", optimized=True)).call(hcq=HCQInfo(("CPU",)))
  run_linear(link_linear(lower_and_compile(UOp(Ops.LINEAR, src=(unwrap(lower_call(launch)),)))), update_stats=False, jit=True)
