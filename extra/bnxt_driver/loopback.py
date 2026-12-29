#!/usr/bin/env python3
"""CPU-driven SEND/RECV through PHY loopback. Run with PYTHONPATH=."""
import time
from tinygrad.device import Device
from tinygrad.helpers import getenv
from tinygrad.runtime.autogen import bnxt
from tinygrad.runtime.drivers.bnxt import BNXTQP, bnxt_alloc, bnxt_register_mem, bnxt_unregister_mem, hwrm

if __name__ == "__main__":
  iface = Device[f"RDMA:{getenv('BNXT_NIC', 0)}"].iface
  tx, rx = BNXTQP(iface), BNXTQP(iface)
  tx.connect(rx.qpn, iface.local_gid, iface.mac)
  rx.connect(tx.qpn, iface.local_gid, iface.mac)
  src, src_pages = bnxt_alloc(iface, size := getenv("SIZE", 0x2000))
  dst, dst_pages = bnxt_alloc(iface, size)
  skey, dkey = bnxt_register_mem(iface, src_pages, size), bnxt_register_mem(iface, dst_pages, size)
  hwrm(iface, "port_phy_cfg", port_id=iface.port_id, enables=bnxt.PORT_PHY_CFG_REQ_ENABLES_LPBK, lpbk=bnxt.PORT_PHY_CFG_REQ_LPBK_LOCAL)
  try:
    time.sleep(1)
    for i in range(getenv("ITERS", 257)):
      src.host[:], dst.host[:] = (message := bytes([i % 255 + 1]) * size), bytes(size)
      if i % 2:  # Force RNR retries at nonzero MSN indices, including after ring wrap.
        tx.post_send(src_pages[0], skey, size)
        time.sleep(0.01)
        rx.post_recv(dst_pages[0], dkey, size)
      else:
        rx.post_recv(dst_pages[0], dkey, size)
        tx.post_send(src_pages[0], skey, size)
      tx.poll(tx.scq, tx.scq_id)
      rx.poll(rx.rcq, rx.rcq_id)
      assert bytes(dst.host[:]) == message, f"loopback mismatch at iteration {i}"
    print(f"BNXT SEND/RECV loopback passed: {i + 1} x {size} bytes")
  finally:
    hwrm(iface, "port_phy_cfg", port_id=iface.port_id, enables=bnxt.PORT_PHY_CFG_REQ_ENABLES_LPBK, lpbk=bnxt.PORT_PHY_CFG_REQ_LPBK_NONE)
    bnxt_unregister_mem(iface, skey)
    bnxt_unregister_mem(iface, dkey)
