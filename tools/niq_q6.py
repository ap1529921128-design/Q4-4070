"""Create a Qwen4 expert mix. Reuse the original PLE split with --ple, never edit it."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import json
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_int6 import DOWN, GGML, GGUFParams, NIQ, PTR, SLAB, TARGET, bf16, fetch, index

Q6_K = 14
EXPERT = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
TENSOR_BYTES = 2048 * 512 // 256 * 210


def transcode(raw, width):
    """Repack the signed codes verbatim, fitting four BF16 scales into Q6_K's scale fields."""
    data = np.ascontiguousarray(raw[:, :width * 3 // 4]).reshape(-1, 3)
    words = data[:, 0].astype("u4")
    words |= data[:, 1].astype("u4") << 8
    words |= data[:, 2].astype("u4") << 16
    codes = ((words[:, None] >> np.array([0, 6, 12, 18], "u4")) & 63).astype("u1")
    groups = codes.reshape(-1, 2, 4, 32)
    out = np.empty((len(groups), 210), "u1")
    low = (groups[:, :, :2] & 15) | (groups[:, :, 2:] << 4)
    out[:, :128] = low.reshape(-1, 128)
    high = groups >> 4
    packed = high[:, :, 0] | (high[:, :, 1] << 2) | (high[:, :, 2] << 4) | (high[:, :, 3] << 6)
    out[:, 128:192] = packed.reshape(-1, 64)
    scales = bf16(raw[:, width * 3 // 4:].tobytes()).reshape(-1, 4)
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("Invalid niq scale")
    base = np.maximum(scales.max(axis=1) / 127, 2 ** -24).astype("<f2")
    if not np.isfinite(base).all():
        raise ValueError("Q6_K scale overflow")
    relative = np.rint(scales / base[:, None]).clip(0, 127).astype("u1")
    out[:, 192:208] = np.repeat(relative, 4, axis=1)
    out[:, 208:] = base.view("u1").reshape(-1, 2)
    return out.reshape(len(raw), -1)


def convert(raw):
    slabs = np.frombuffer(raw, "u1").reshape(-1, SLAB)
    gate_up = transcode(slabs[:, :DOWN], 1024 * 2048)
    return {"gate": gate_up[:, :TENSOR_BYTES], "up": gate_up[:, TENSOR_BYTES:],
            "down": transcode(slabs[:, DOWN:], 2048 * 512)}


def layer_blocks(layer, files, local):
    key = f"model.language_model.layers.{layer}.mlp.experts.int6_slab"
    name = files[key]
    if Path(name).name != name:
        raise ValueError("Expected a shard filename")

    def read(start, count):
        if not local:
            for delay in (5, 15, 30):
                try:
                    return fetch(NIQ + name, start, count)
                except (OSError, EOFError):
                    print(f"Retrying layer {layer} at {start} in {delay}s", flush=True)
                    time.sleep(delay)
            return fetch(NIQ + name, start, count)
        with (local / name).open("rb") as shard:
            shard.seek(start)
            data = shard.read(count)
            if len(data) != count:
                raise EOFError(name)
            return data

    header = read(0, 16384)
    size = struct.unpack_from("<Q", header)[0]
    if size > 8 << 20:
        raise ValueError("Unexpected expert shard header")
    if size > len(header) - 8:
        header = read(0, size + 8)
    desc = json.loads(header[8:8 + size])[key]
    lo, hi = desc["data_offsets"]
    if desc["shape"] != [256, SLAB] or desc["dtype"] != "U8" or hi - lo != 256 * SLAB:
        raise ValueError(f"Unexpected expert layout {desc}")
    def read_block(start):
        return read(8 + size + lo + SLAB * start, 16 * SLAB)

    # Overlap one remote range request with CPU unpacking, keeping memory bounded.
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {start: pool.submit(read_block, start) for start in (0, 16)}
        for start in range(0, 256, 16):
            block = pending.pop(start).result()
            if start + 32 < 256:
                pending[start + 32] = pool.submit(read_block, start + 32)
            for offset in range(0, 16, 2):
                yield start + offset, convert(block[offset * SLAB:(offset + 2) * SLAB])


def layout(filename, layers):
    lib = c.CDLL(str(GGML))
    lib.gguf_init_from_file.restype = PTR
    for name in ("gguf_get_tensor_offset", "gguf_get_tensor_size", "gguf_get_data_offset", "gguf_get_meta_size"):
        getattr(lib, name).restype = c.c_size_t
    lib.gguf_get_n_tensors.restype = c.c_longlong
    lib.gguf_get_tensor_name.restype = c.c_char_p
    ctx = PTR(lib.gguf_init_from_file(str(filename).encode(), GGUFParams(True, None)))
    if not ctx:
        raise ValueError(filename)
    try:
        copy, replace = {}, {}
        base = lib.gguf_get_data_offset(ctx)
        for i in range(lib.gguf_get_n_tensors(ctx)):
            idx = c.c_longlong(i)
            name = lib.gguf_get_tensor_name(ctx, idx)
            match = EXPERT.fullmatch(name.decode())
            if match and int(match[1]) in layers:
                replace[i] = (int(match[1]), match[2], name)
            else:
                copy[i] = base + lib.gguf_get_tensor_offset(ctx, idx), lib.gguf_get_tensor_size(ctx, idx)
        if len(replace) != 3 * len(layers):
            raise ValueError("Expected three packed expert tensors per layer")
        for layer, kind, name in replace.values():
            lib.gguf_set_tensor_type(ctx, name, Q6_K)
        meta = c.create_string_buffer(lib.gguf_get_meta_size(ctx))
        lib.gguf_get_meta_data(ctx, meta)
        targets = {layer: {} for layer in layers}
        new_base = lib.gguf_get_data_offset(ctx)
        total = new_base
        jobs = []
        for i in range(lib.gguf_get_n_tensors(ctx)):
            idx = c.c_longlong(i)
            dest = new_base + lib.gguf_get_tensor_offset(ctx, idx)
            length = lib.gguf_get_tensor_size(ctx, idx)
            total = max(total, dest + length)
            if i in replace:
                layer, kind, _ = replace[i]
                if length != TENSOR_BYTES * 256:
                    raise ValueError("Unexpected expert dimensions")
                targets[layer][kind] = dest
            else:
                jobs.append((*copy[i], dest))
        return meta.raw, total, jobs, targets
    finally:
        lib.gguf_free(ctx)


def build(args):
    layers = set(args.layers)
    if not layers or not layers <= set(range(40)):
        raise ValueError("Choose layers 0 through 39")
    if args.out.exists() or args.out.suffix != ".gguf" or args.out.name.endswith("-of-00002.gguf"):
        raise ValueError("Choose a new, unsplit filename such as mixed.gguf")
    # This converter is only for the original Unsloth Qwen4 split used in Q4-4070.
    if TARGET.stat().st_size != 24719106144:
        raise ValueError("Unexpected base checkpoint")
    meta, total, jobs, targets = layout(TARGET, layers)
    print("Output bytes", total, "INT6 input bytes", len(layers) * 256 * SLAB, flush=True)
    if args.dry_run:
        return
    if shutil.disk_usage(args.out.parent).free < total + (2 << 30):
        raise OSError("Insufficient space for GGUF")
    files = (json.loads((args.local / "model.safetensors.index.json").read_text("utf8"))["weight_map"]
             if args.local else index(NIQ))
    with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(meta)
            with TARGET.open("rb") as src:
                for start, size, dest in jobs:
                    src.seek(start)
                    out.seek(dest)
                    while size:
                        data = src.read(min(8 << 20, size))
                        if not data:
                            raise EOFError(TARGET)
                        out.write(data)
                        size -= len(data)
            for layer in sorted(layers):
                for offset, matrices in layer_blocks(layer, files, args.local):
                    if offset % 64 == 0:
                        print("layer", layer, "expert", offset, flush=True)
                    for kind, matrix in matrices.items():
                        out.seek(targets[layer][kind] + offset * TENSOR_BYTES)
                        out.write(matrix.tobytes())
            out.close()
            if tmp.stat().st_size != total:
                raise ValueError("Incomplete output")
            tmp.rename(args.out)
        finally:
            out.close()
            tmp.unlink(missing_ok=True)
    print("GGUF", args.out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    select = cli.add_mutually_exclusive_group(required=True)
    select.add_argument("--layers", type=int, nargs="+")
    select.add_argument("--all-layers", action="store_const", dest="layers", const=list(range(40)))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--dry-run", action="store_true")
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--local", type=Path)
    source.add_argument("--modelscope", action="store_true", help="range-read 600 MiB per selected layer")
    build(cli.parse_args())
