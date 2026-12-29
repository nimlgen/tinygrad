#!/usr/bin/env python3
"""CPU-driven SEND/RECV between hosts. Sync the tree first and run with PYTHONPATH=."""
import json, shlex, subprocess, sys, time
from tinygrad.device import Device
from tinygrad.helpers import getenv
from tinygrad.runtime.drivers.bnxt import BNXTQP, bnxt_alloc, bnxt_register_mem

SIZE, ITERS = getenv("SIZE", 0x2000), getenv("ITERS", 257)

def read_json(stream):
  for line in stream:
    try: return json.loads(line)
    except json.JSONDecodeError: print(line, end="")
  raise RuntimeError("peer disconnected")

def write_json(stream, obj):
  stream.write(json.dumps(obj) + "\n")
  stream.flush()

def endpoint():
  iface = Device[f"RDMA:{getenv('BNXT_NIC', 0)}"].iface
  mem, pages = bnxt_alloc(iface, SIZE)
  return iface, BNXTQP(iface), mem.host, pages[0], bnxt_register_mem(iface, pages, SIZE)

def info(iface, qp): return {"qpn":qp.qpn, "gid":iface.local_gid.hex(), "mac":iface.mac}
def connect(qp, peer): qp.connect(peer["qpn"], bytes.fromhex(peer["gid"]), peer["mac"])

def server():
  iface, qp, mem, addr, key = endpoint()
  write_json(sys.stdout, info(iface, qp))
  connect(qp, read_json(sys.stdin))
  for i in range(ITERS):
    mem[:] = bytes(SIZE)
    qp.post_recv(addr, key, SIZE)
    qp.poll(qp.rcq, qp.rcq_id)
    assert bytes(mem[:]) == bytes([i % 255 + 1]) * SIZE, f"receive mismatch at iteration {i}"
  write_json(sys.stdout, {"received":ITERS})

if __name__ == "__main__":
  if "--server" in sys.argv: server()
  else:
    env = {"PYTHONPATH":".", "BNXT_NIC":str(getenv("REMOTE_NIC", 0)), "SIZE":str(SIZE), "ITERS":str(ITERS)}
    command = f"cd {shlex.quote(getenv('REMOTE_DIR', 'tinygrad'))} && " + shlex.join([
      "env", *(f"{k}={v}" for k, v in env.items()), "python3", "-u", "extra/bnxt_driver/connect.py", "--server"])
    with subprocess.Popen(["ssh", "-o", "BatchMode=yes", getenv("REMOTE_HOST", "192.168.52.213"), command],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as remote:
      peer = read_json(remote.stdout)
      iface, qp, mem, addr, key = endpoint()
      write_json(remote.stdin, info(iface, qp))
      connect(qp, peer)
      start = time.perf_counter()
      for i in range(ITERS):
        mem[:] = bytes([i % 255 + 1]) * SIZE
        qp.post_send(addr, key, SIZE)
        qp.poll(qp.scq, qp.scq_id)
      assert read_json(remote.stdout) == {"received":ITERS}
      assert remote.wait() == 0
      print(f"BNXT SEND/RECV passed: {ITERS} x {SIZE} bytes, {SIZE * ITERS / (time.perf_counter() - start) / 1e9:.3f} GB/s")
