
class MockUSB:
  def __init__(self, mem):
    self.mem = mem
  def read(self, address, size): return bytes(self.mem[address:address+size])
  def write(self, address, data): self.mem[address:address+len(data)] = data
  def pcie_mem_read(self, address, nbytes): return bytes(self.mem[address:address+nbytes])
  def pcie_mem_write(self, address, data): self.mem[address:address+len(data)] = data
