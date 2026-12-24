"""Compare sampled niq INT6 experts to BF16 and local GGUF. Requires NumPy, CUDA driver & NVRTC."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
import struct
import time
import urllib.request

import numpy as np

BASE = "https://www.modelscope.cn/models/"
NIQ = BASE + "nihilityers/Qwen4-35B-A3B-int6/resolve/master/"
BF16 = BASE + "Qwen/Qwen4-35B-A3B/resolve/master/"
ROOT = Path(__file__).resolve().parents[1]
TARGET = Path(os.environ.get("Q4_UD_MODEL") or ROOT / "models" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
GGML = Path(os.environ.get("Q4_RUNTIME_DIR") or ROOT / "runtime" / "b13132").resolve() / "ggml-base.dll"
SAMPLES = [(0, 0), (19, 127), (39, 255)]
SLAB = 2457600
DOWN = 1638400
PTR = c.c_void_p


def fetch(url, start, count):
    last = start + count - 1
    for attempt in range(3):
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{last}"})
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                if r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{last}/"):
                    raise ValueError("The server did not honor the requested byte range")
                data = r.read(count)
                if len(data) != count:
                    raise EOFError("Incomplete weight sample")
                return data
        except (OSError, ValueError, EOFError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def index(repo):
    with urllib.request.urlopen(repo + "model.safetensors.index.json", timeout=30) as r:
        return json.load(r)["weight_map"]


def sample(repo, files, name, expert, shape, dtype, folder):
    path = folder / (name + f".{expert}.bin") if folder else None
    width = int(np.prod(shape)) * (2 if dtype == "BF16" else 1)
    if path and path.exists() and path.stat().st_size == width:
        return path.read_bytes()
    url = repo + files[name]
    header = fetch(url, 0, 16384)
    size = struct.unpack_from("<Q", header)[0]
    if size > 8 << 20:
        raise ValueError("Invalid safetensors header")
    if size + 8 > len(header):
        header = fetch(url, 0, size + 8)
    desc = json.loads(header[8:8 + size])[name]
    lo, hi = desc["data_offsets"]
    if desc["dtype"] != dtype or desc["shape"] != [256, *shape] or hi - lo != 256 * width:
        raise ValueError(f"Unexpected tensor layout {name} {desc}")
    raw = fetch(url, 8 + size + lo + expert * width, width)
    if path:
        path.write_bytes(raw)
    return raw


def weights(folder, samples):
    niq, ref = index(NIQ), index(BF16)
    print("niq shards", len(set(niq.values())), "INT6 layers", sum(k.endswith(".int6_slab") for k in niq))
    for layer, expert in samples:
        prefix = f"model.language_model.layers.{layer}.mlp.experts."
        data = sample(NIQ, niq, prefix + "int6_slab", expert, (SLAB,), "U8", folder)
        gate = sample(BF16, ref, prefix + "gate_up_proj", expert, (1024, 2048), "BF16", folder)
        down = sample(BF16, ref, prefix + "down_proj", expert, (2048, 512), "BF16", folder)
        yield layer, expert, data, (bf16(gate).reshape(1024, 2048), bf16(down).reshape(2048, 512))


def bf16(raw):
    return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")


def unpack(raw, rows, cols):
    length = rows * cols * 3 // 4
    data = np.frombuffer(raw[:length], "u1").reshape(-1, 3).astype("i4")
    words = data[:, 0] + (data[:, 1] << 8) + (data[:, 2] << 16)
    codes = ((words[:, None] >> np.array([0, 6, 12, 18], "i4")) & 63) - 32
    scale = bf16(raw[length:])
    return (codes.reshape(-1, 64).astype("f4") * scale[:, None]).reshape(rows, cols)


class GGUFParams(c.Structure):
    _fields_ = [("no_alloc", c.c_bool), ("ctx", PTR)]


class Traits(c.Structure):
    _fields_ = [("name", c.c_char_p), ("block", c.c_longlong), ("interleave", c.c_longlong),
                ("size", c.c_size_t), ("quant", c.c_bool), ("to_float", PTR)]


def local_experts(filename, samples):
    lib = c.CDLL(str(GGML))
    lib.gguf_init_from_file.restype = PTR
    lib.gguf_get_data_offset.restype = c.c_size_t
    lib.gguf_get_tensor_offset.restype = c.c_size_t
    lib.gguf_get_tensor_size.restype = c.c_size_t
    lib.gguf_find_tensor.restype = c.c_longlong
    lib.ggml_get_type_traits.restype = c.POINTER(Traits)
    ctx = PTR(lib.gguf_init_from_file(str(filename).encode(), GGUFParams(True, None)))
    if not ctx:
        raise ValueError(filename)
    try:
        result = {}
        with filename.open("rb") as f:
            base = lib.gguf_get_data_offset(ctx)
            for layer, expert in samples:
                tensors = []
                for kind in ("gate", "up", "down"):
                    name = f"blk.{layer}.ffn_{kind}_exps.weight".encode()
                    idx = c.c_longlong(lib.gguf_find_tensor(ctx, name))
                    if idx.value < 0:
                        raise ValueError(name)
                    traits = lib.ggml_get_type_traits(lib.gguf_get_tensor_type(ctx, idx)).contents
                    length = lib.gguf_get_tensor_size(ctx, idx) // 256
                    if not traits.to_float or length != 1048576 // traits.block * traits.size:
                        raise ValueError(name)
                    f.seek(base + lib.gguf_get_tensor_offset(ctx, idx) + expert * length)
                    raw = f.read(length)
                    if len(raw) != length:
                        raise EOFError(filename)
                    output = np.empty(1048576, "f4")
                    unpack_fn = c.CFUNCTYPE(None, PTR, PTR, c.c_longlong)(traits.to_float)
                    unpack_fn(raw, output.ctypes.data, output.size)
                    tensors.append(output.reshape(-1, 512 if kind == "down" else 2048))
                result[layer] = np.vstack(tensors[:2]), tensors[2]
        return result
    finally:
        lib.gguf_free(ctx)


def check(status):
    if status:
        raise RuntimeError(f"CUDA/NVRTC error {status}")


def compile_ptx(path):
    with os.add_dll_directory(str(path.parent)):
        # NVRTC looks up builtins by basename during compilation on Windows.
        builtins = list(path.parent.glob("nvrtc-builtins64_*.dll"))
        if len(builtins) == 1:
            c.CDLL(str(builtins[0]))
        lib = c.CDLL(str(path))
        program = PTR()
        kernel = Path(__file__).with_name("niq_expert.cu").read_bytes()
        check(lib.nvrtcCreateProgram(c.byref(program), kernel, b"niq.cu", 0, None, None))
        try:
            options = (c.c_char_p * 1)(b"--gpu-architecture=compute_89")
            status = lib.nvrtcCompileProgram(program, 1, options)
            size = c.c_size_t()
            if status:
                check(lib.nvrtcGetProgramLogSize(program, c.byref(size)))
                log = c.create_string_buffer(size.value)
                check(lib.nvrtcGetProgramLog(program, log))
                raise RuntimeError(log.value.decode())
            check(lib.nvrtcGetPTXSize(program, c.byref(size)))
            ptx = c.create_string_buffer(size.value)
            check(lib.nvrtcGetPTX(program, ptx))
            return ptx
        finally:
            lib.nvrtcDestroyProgram(c.byref(program))


def cuda_expert(ptx, slab, vector):
    cuda = c.WinDLL("nvcuda.dll", winmode=0x800)
    check(cuda.cuInit(0))
    ctx, module, gemv, activation = PTR(), PTR(), PTR(), PTR()
    check(cuda.cuCtxCreate_v2(c.byref(ctx), 0, 0))
    try:
        check(cuda.cuModuleLoadData(c.byref(module), ptx))
        check(cuda.cuModuleGetFunction(c.byref(gemv), module, b"int6_gemv"))
        check(cuda.cuModuleGetFunction(c.byref(activation), module, b"swiglu"))

        def allocate(n, raw=None):
            ptr = PTR()
            check(cuda.cuMemAlloc_v2(c.byref(ptr), c.c_size_t(n)))
            if raw is not None:
                check(cuda.cuMemcpyHtoD_v2(ptr, raw, c.c_size_t(n)))
            return ptr

        def run(function, grid, x, y, *args):
            args = [a if isinstance(a, PTR) else c.c_int(a) for a in args]
            params = (PTR * len(args))(*(c.addressof(a) for a in args))
            check(cuda.cuLaunchKernel(function, grid, 1, 1, x, y, 1, 0, None, params, None))

        weights_gpu = allocate(SLAB, slab)
        inputs = allocate(8192, vector.tobytes())
        gate_up, hidden, out = allocate(4096), allocate(2048), allocate(8192)
        run(gemv, 128, 32, 8, weights_gpu, inputs, gate_up, 0, 1024, 2048)
        run(activation, 2, 256, 1, gate_up, hidden)
        run(gemv, 256, 32, 8, weights_gpu, hidden, out, DOWN, 2048, 512)
        result = np.empty(2048, "f4")
        check(cuda.cuMemcpyDtoH_v2(PTR(result.ctypes.data), out, c.c_size_t(result.nbytes)))
        return result
    finally:
        check(cuda.cuCtxDestroy_v2(ctx))


def forward(matrices, vectors):
    gate_up, down = matrices
    gate, up = np.split(gate_up @ vectors, 2)
    return down @ (gate * up / (1 + np.exp(-gate)))


def relative(value, reference):
    return float(np.linalg.norm(value - reference) / np.linalg.norm(reference))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, help="optional sample cache, about 25 MiB")
    cli.add_argument("--target", type=Path, default=TARGET)
    cli.add_argument("--nvrtc", type=Path, help="NVRTC DLL next to its matching nvrtc-builtins DLL")
    cli.add_argument("--download-only", action="store_true")
    args = cli.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    if args.download_only and not args.cache:
        cli.error("--download-only requires --cache")
    if not args.download_only:
        if not args.nvrtc or not args.nvrtc.is_file():
            cli.error("Set --nvrtc to the path of the CUDA Toolkit NVRTC DLL")
        if not args.target.is_file() or not GGML.is_file():
            cli.error("Check --target and Q4_RUNTIME_DIR")
    samples = list(weights(args.cache, SAMPLES))
    if args.download_only:
        return
    local = local_experts(args.target, SAMPLES)
    ptx = compile_ptx(args.nvrtc.resolve())
    rng = np.random.default_rng(4070)
    for layer, expert, slab, ref in samples:
        matrices = unpack(slab[:DOWN], 1024, 2048), unpack(slab[DOWN:], 2048, 512)
        inputs = rng.standard_normal((2048, 16), dtype="f4")
        expected = forward(ref, inputs)
        cpu = forward(matrices, inputs)
        gpu = cuda_expert(ptx, slab, inputs[:, 0].copy())
        diff = relative(gpu, cpu[:, 0])
        if not diff < 1e-4:
            raise ValueError(f"GPU mismatch {diff}")
        row = {"layer": layer, "expert": expert, "cuda_vs_cpu": diff}
        for key, mats in (("int6", matrices), ("gguf", local[layer])):
            row[key] = {"gate_up": relative(mats[0], ref[0]), "down": relative(mats[1], ref[1]),
                        "output": relative(forward(mats, inputs), expected)}
        print(json.dumps(row))


if __name__ == "__main__":
    main()
