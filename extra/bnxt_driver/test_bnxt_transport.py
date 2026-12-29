import ctypes, unittest
from types import SimpleNamespace

from tinygrad.device import Buffer
from tinygrad.runtime.autogen import bnxt
from tinygrad.runtime.drivers.bnxt import State, hwrm, hwrm_send

def reply(iface, out_type):
  req = bnxt.struct_hwrm_cmd_hdr.from_buffer_copy(bytes(iface.state.req))
  out = out_type(req_type=req.req_type, seq_id=req.seq_id, resp_len=ctypes.sizeof(out_type), valid=1)
  iface.resp.host[:ctypes.sizeof(out_type)] = bytes(out)

class TestHWRM(unittest.TestCase):
  def test_request(self):
    ran, resp = [], Buffer("CPU", 0x1000, initial_value=bytes(0x1000))
    iface = SimpleNamespace(state=State.from_buffer(bytearray(ctypes.sizeof(State))), resp=resp, resp_addr=0x6789a000, hwrm_seq=0)
    iface.run = lambda fn: (ran.append(fn), reply(iface, bnxt.struct_hwrm_func_qcaps_output))
    hwrm(iface, "func_qcaps", fid=0xffff)
    req = bnxt.struct_hwrm_func_qcaps_input.from_buffer_copy(bytes(iface.state.req))
    self.assertEqual((req.req_type, req.seq_id, req.resp_addr, req.fid),
      (bnxt.HWRM_FUNC_QCAPS, 1, iface.resp_addr, 0xffff))
    self.assertEqual(ran, [hwrm_send])

if __name__ == "__main__": unittest.main()
