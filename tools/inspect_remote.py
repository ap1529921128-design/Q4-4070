"""Check GGUF layout with the installed backend, downloading only bounded header ranges."""
import argparse
from contextlib import nullcontext
import ctypes as c
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request
import urllib.parse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_int6 import GGML, GGUFParams, PTR, fetch

REPO = "unsloth/Qwen3.5-122B-A10B-GGUF"


def library():
    lib = c.CDLL(str(GGML))
    lib.gguf_init_from_buffer.restype = PTR
    lib.gguf_get_data_offset.restype = c.c_size_t
    lib.gguf_get_tensor_size.restype = c.c_size_t
    lib.gguf_get_tensor_offset.restype = c.c_size_t
    lib.gguf_get_tensor_name.restype = c.c_char_p
    lib.gguf_get_n_tensors.restype = c.c_longlong
    lib.gguf_find_key.restype = c.c_longlong
    lib.gguf_get_val_str.restype = c.c_char_p
    return lib


def field(lib, ctx, key):
    idx = c.c_longlong(lib.gguf_find_key(ctx, key.encode()))
    if idx.value < 0:
        return None
    kind = lib.gguf_get_kv_type(ctx, idx)
    if kind == 8:
        return lib.gguf_get_val_str(ctx, idx).decode()
    if kind == 4:
        return lib.gguf_get_val_u32(ctx, idx)
    if kind == 2:
        return lib.gguf_get_val_u16(ctx, idx)
    raise ValueError((key, kind))


def sparse_header(path, header, file_size):
    """Give b13132's no-allocation estimator the original offsets on NTFS."""
    import msvcrt

    with path.open("xb") as stream:
        handle = PTR(msvcrt.get_osfhandle(stream.fileno()))
        received = c.c_ulong()
        # FSCTL_SET_SPARSE must succeed before extending the file.
        if not c.windll.kernel32.DeviceIoControl(handle, 0x900C4, None, 0, None, 0, c.byref(received), None):
            raise OSError("Choose a local NTFS directory that supports sparse files")
        stream.write(header)
        stream.flush()
        # Windows CRT truncate writes real zero blocks. Advance the NTFS end-of-file
        # marker directly to keep the space beyond the header unallocated.
        win = c.windll.kernel32
        if not win.SetFilePointerEx(handle, c.c_longlong(file_size), None, 0) or not win.SetEndOfFile(handle):
            raise c.WinError()
        high = c.c_ulong()
        win.GetCompressedFileSizeW.restype = c.c_ulong
        low = win.GetCompressedFileSizeW(str(path), c.byref(high))
        if (high.value << 32) + low > len(header) + (1 << 20):
            raise OSError("Sparse header allocation exceeded the read budget")


def estimate(path, context, batch):
    # --fit-print calls common_fit_print with no_alloc=true. Never run inference on these files.
    cmd = [str(GGML.parent / "llama-fit-params.exe"), "-m", str(path), "--fit-print", "on",
           "-ngl", "999", "-ot", "exps=CPU", "-fa", "on", "-c", str(context),
           "-b", str(batch), "-ub", str(batch), "--moe-cache-mib", "0"]
    run = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=90)
    if run.returncode:
        raise RuntimeError(run.stderr[-1600:])
    device_memory = {}
    for line in run.stdout.splitlines():
        match = re.fullmatch(r"(CUDA\d+|Host)\s+(\d+)\s+(\d+)\s+(\d+)\s*", line)
        if match:
            device_memory[match[1]] = dict(zip(("model", "context", "compute"), map(int, match.groups()[1:])))
    if "CUDA0" not in device_memory or "Host" not in device_memory:
        raise ValueError(run.stdout[-600:] + run.stderr[-600:])
    return dict(ctx=context, batch=batch, expert_cache_mib=0, estimated_mib=device_memory)


def inspect(lib, repo, shards, temp=None):
    total, experts, other, received = 0, 0, 0, 0
    info = {}
    for part, item in enumerate(shards):
        length = item["Size"]
        url = "https://www.modelscope.cn/models/" + repo + "/resolve/master/" + urllib.parse.quote(item["Path"])
        size = min(length, (12 << 20) if part == 0 else (1 << 20))
        raw = fetch(url, 0, size)
        received += size
        ctx = PTR(lib.gguf_init_from_buffer(raw, c.c_size_t(size), GGUFParams(True, None)))
        if not ctx:
            raise ValueError("Unsupported GGUF or header larger than configured read bound")
        try:
            count = field(lib, ctx, "split.count") or 1
            number = field(lib, ctx, "split.no") or 0
            if count != len(shards) or number != part:
                raise ValueError("Unexpected shard order")
            if part == 0:
                arch = field(lib, ctx, "general.architecture")
                info["architecture"] = arch
                for key in ["block_count", "context_length", "expert_count", "expert_used_count"]:
                    info[key] = field(lib, ctx, arch + "." + key)
            offset = lib.gguf_get_data_offset(ctx)
            if offset > len(raw):
                raise ValueError("Incomplete GGUF header")
            if temp:
                sparse_header(Path(temp) / f"layout-{part+1:05}-of-{len(shards):05}.gguf",
                              raw[:offset], length)
            for i in range(lib.gguf_get_n_tensors(ctx)):
                idx = c.c_longlong(i)
                nbytes = lib.gguf_get_tensor_size(ctx, idx)
                end = offset + lib.gguf_get_tensor_offset(ctx, idx) + nbytes
                if end > length:
                    raise ValueError("Tensor exceeds the listed file size")
                if b"_exps." in lib.gguf_get_tensor_name(ctx, idx):
                    experts += nbytes
                else:
                    other += nbytes
            total += length
        finally:
            lib.gguf_free(ctx)
    info.update(shards=len(shards), read_bytes=received, total_gib=round(total / 2**30, 3),
                experts_gib=round(experts / 2**30, 3), other_gib=round(other / 2**30, 3))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--quant", nargs="+", default=["UD-IQ3_XXS"])
    parser.add_argument("--fit-dir", type=Path, help="directory for temporary sparse headers used only by llama-fit-params")
    parser.add_argument("--ctx", type=int, nargs="+", default=[8192, 16384])
    parser.add_argument("--batch", type=int, default=512, choices=[128, 256, 512, 1024, 2048])
    args = parser.parse_args()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo):
        parser.error("expected owner/repository")
    api = f"https://www.modelscope.cn/api/v1/models/{args.repo}/repo/files?Revision=master&Recursive=true"
    with urllib.request.urlopen(api, timeout=25) as response:
        files = json.load(response)["Data"]["Files"]
    lib = library()
    for quant in args.quant:
        pattern = re.compile("-" + re.escape(quant) + r"(?:-\d{5}-of-\d{5})?\.gguf$")
        parts = sorted([item for item in files if pattern.search(item["Name"])], key=lambda x: x["Name"])
        if not parts:
            raise ValueError(f"Missing {quant}")
        stage = tempfile.TemporaryDirectory(dir=args.fit_dir) if args.fit_dir else nullcontext()
        with stage as temp:
            info = inspect(lib, args.repo, parts, temp)
            if temp:
                first = Path(temp) / f"layout-00001-of-{len(parts):05}.gguf"
                if any(not 2048 <= ctx <= min(info['context_length'], 278528) for ctx in args.ctx):
                    parser.error("requested context is outside the model range")
                info["fit"] = [estimate(first, ctx, args.batch) for ctx in args.ctx]
            print(quant, json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
