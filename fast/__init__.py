"""Shared build helper of the fast (CUDA C++) engines.

    lib = fast.load("path/to/engine.cu", defines={"FLAG": 1}, libs=("cublasLt",))

compiles the source once with nvcc (sm_90a, -O3) and returns it as a ctypes.CDLL. The
shared object is cached under $CEF_BUILD_DIR (default: build/fast in the repository),
keyed by a hash of the source text, the defines and the libraries, so every engine
variant gets its own file and an unchanged source is never rebuilt. Concurrent
processes compile to a private temporary name and rename atomically. Set $NVCC to use
another compiler (default /usr/local/cuda/bin/nvcc).
"""
import ctypes
import hashlib
import os
import subprocess

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOADED = {}


def build_dir():
    return os.environ.get("CEF_BUILD_DIR") or os.path.join(_ROOT, "build", "fast")


def load(src_path, defines=None, libs=("cublasLt",)):
    with open(src_path, encoding="utf-8") as fh:
        src = fh.read()
    flags = [f"-D{k}={v}" for k, v in sorted((defines or {}).items())]
    link = [f"-l{name}" for name in libs]
    key = hashlib.sha256("\0".join([src, *flags, *link]).encode("utf-8")).hexdigest()[:16]
    if key in _LOADED:
        return _LOADED[key]
    out_dir = build_dir()
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src_path))[0]
    so_path = os.path.join(out_dir, f"{os.path.basename(os.path.dirname(src_path))}_{stem}_{key}.so")
    if not os.path.exists(so_path):
        cu_path = so_path[:-3] + ".cu"          # nvcc reads the hashed copy, not the live file
        with open(cu_path, "w", encoding="utf-8") as fh:
            fh.write(src)
        tmp = f"{so_path}.{os.getpid()}.tmp"
        nvcc = os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc")
        subprocess.check_call([nvcc, "-O3", "-arch=sm_90a", "-shared", "-Xcompiler", "-fPIC",
                               *flags, cu_path, "-o", tmp, "-L/usr/local/cuda/lib64", *link])
        os.replace(tmp, so_path)
    lib = ctypes.CDLL(so_path)
    _LOADED[key] = lib
    return lib
