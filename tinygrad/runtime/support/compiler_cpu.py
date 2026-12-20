import subprocess, tempfile, pathlib, re
from tinygrad.renderer import Compiler, CompileError
from tinygrad.helpers import getenv, capstone_flatdump, cpu_objdump, dedup
from tinygrad.runtime.autogen import tcc

class ClangCompiler(Compiler):
  def __init__(self, arch:list[str], cachekey="compile_clang_obj"):
    assert len(arch) >= 2, f"invalid arch string: {','.join(arch)!r}, expected '<arch>,<cpu>,[<feats>]' (eg. 'x86_64,znver2')"
    self.arch, cpu, *feats = arch
    match self.arch:
      case "x86_64": self.args = [f"-march={cpu}"] + [f"-mno{f}" if f.startswith("-") else f"-m{f}" for f in feats]
      # on arm march means "runs on this arch and superset" instead of "optimize for this arch". x86 march == arm mcpu
      # x18 is a reserved platform register. It is clobbered on context switch in macos and is used to store TEB pointer in windows on arm
      case "arm64": self.args = ["-ffixed-x18", "-mcpu=" + "+".join([cpu] + ["no"+f[1:] if f.startswith("-") else f for f in feats])]
      case "riscv64": self.args = ["-march=" + "_".join(["rv64g" if cpu == "native" else cpu] + feats)]
      case _: raise RuntimeError(f"unsupported arch: {self.arch!r}")
    super().__init__(f"{cachekey}_{'_'.join(arch)}")

  def compile(self, src:str) -> bytes:
    """Compile C source to ELF object file (before linking)."""
    # -fno-math-errno is required for __builtin_sqrt to become an instruction instead of a function call
    return subprocess.check_output([getenv("CC", 'clang'), '-c', '-x', 'c', '-O2', '-fPIC', '-ffreestanding', '-fno-math-errno', '-nostdlib',
                                    '-fno-ident', f'--target={self.arch}-none-unknown-elf', *self.args, '-', '-o', '-'], input=src.encode('utf-8'))

  def disassemble(self, lib: bytes): cpu_objdump(lib)

class TCCCompiler(ClangCompiler):
  def __init__(self, arch:list[str], cachekey:str):
    tcc.tcc_delete(tcc.tcc_new())
    super().__init__(arch, cachekey)

  def compile(self, src:str) -> bytes:
    with tempfile.NamedTemporaryFile() as f:
      tcc.tcc_set_output_type(s:=tcc.tcc_new(), tcc.TCC_OUTPUT_OBJ)
      err = tcc.tcc_compile_string(s, src.encode()) or tcc.tcc_output_file(s, f.name.encode())
      if tcc.tcc_delete(s) or err: raise CompileError("tcc")
      return pathlib.Path(f.name).read_bytes()

SDCC = ["sdcc", "-mmcs51", "--model-large", "--stack-auto", "--xstack"] # locals live on an external stack, direct ram has 64 bytes for programs

class SDCCCompiler(Compiler): # 8051: a relocatable object, the node links it where it loads it
  def __init__(self): super().__init__("compile_sdcc")
  def compile(self, src:str) -> bytes:
    with tempfile.TemporaryDirectory() as d:
      links = "".join(f"extern __xdata unsigned char {sym}[];\n" for sym in dedup(re.findall(r"\bL_\w+", src))) # what the node links
      pathlib.Path(d, "p.c").write_text(links + src)
      subprocess.check_output([*SDCC, "--std-c11", "--opt-code-size", "-c", "p.c", "-o", "p.rel"], cwd=d, stderr=subprocess.STDOUT)
      return pathlib.Path(d, "p.rel").read_bytes()

class X86Compiler(Compiler):
  def __init__(self): super().__init__(None)
  def compile(self, src:str) -> bytes: return bytes.fromhex(src)
  def disassemble(self, lib:bytes): return capstone_flatdump(lib, "x86_64")
