"""Build a Qwen4 DFlash2 Q8_0 GGUF from the local BF16 checkpoint and target tokenizer."""
import argparse
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
IQ3 = Path(os.environ.get("Q4_IQ3_DIR") or MODELS) / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
UD = Path(os.environ.get("Q4_UD_MODEL") or MODELS / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
DRAFT = MODELS / "DFlash2"
DEST = Path(os.environ.get("Q4_DRAFT_MODEL") or MODELS / "qwen4-dflash2-q8.gguf")
SCALARS = ("B", "b", "H", "h", "I", "i", "f", "?", None, None, "Q", "q", "d")
NAMES = {
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
}
LAYER = {
    "attention_conv.base_kernel": "attn_conv_base",
    "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
    "mlp_conv.base_kernel": "ffn_conv_base",
    "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    **{f"self_attn.{k}_proj.weight": f"attn_{k}.weight" for k in "qkv"},
    **{f"self_attn.{k}_norm.weight": f"attn_{k}_norm.weight" for k in "qk"},
}


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def scalar(file, fmt):
    return struct.unpack("<" + fmt, file.read(struct.calcsize("<" + fmt)))[0]


def string(text):
    raw = text.encode()
    return pack("Q", len(raw)) + raw


def skip(file, kind, count=1):
    if kind == 8:
        for _ in range(count):
            file.seek(scalar(file, "Q"), 1)
    elif kind == 9:
        skip(file, scalar(file, "I"), scalar(file, "Q"))
    else:
        file.seek(count * struct.calcsize("<" + SCALARS[kind]), 1)


def tokenizer(target):
    entries = []
    with target.open("rb") as file:
        if file.read(8) != b"GGUF\x03\0\0\0":
            raise ValueError("Expected GGUF v3")
        scalar(file, "Q")
        for _ in range(scalar(file, "Q")):
            start = file.tell()
            key = file.read(scalar(file, "Q")).decode()
            skip(file, scalar(file, "I"))
            if key.startswith("tokenizer.ggml.") and key != "tokenizer.ggml.mask_token_id":
                length = file.tell() - start
                file.seek(start)
                entries.append(file.read(length))
    if not entries:
        raise ValueError("Missing target vocabulary")
    return entries


def entry(name, value):
    if isinstance(value, list):
        inner = 7 if isinstance(value[0], bool) else 5
        data = pack("IIQ", 9, inner, len(value)) + pack(SCALARS[inner] * len(value), *value)
    elif isinstance(value, str):
        data = pack("I", 8) + string(value)
    elif isinstance(value, float):
        data = pack("If", 6, value)
    elif isinstance(value, bool):
        data = pack("I?", 7, value)
    else:
        data = pack("II", 4, value)
    return string(name) + data


def metadata(cfg):
    draft = cfg["dflash_config"]
    if (cfg["architectures"] != ["DFlash2DraftModel"] or cfg["vocab_size"] != 248320
            or draft["mask_token_id"] != 248077 or draft["block_size"] != 8
            or draft["target_layer_ids"] != [19, 23, 27, 31, 35]
            or not cfg["rope_is_neox_style"] or not cfg["is_causal"]):
        raise ValueError("Expected Qwen4-35B-A3B DFlash2, block size 8")
    fields = {
        "general.architecture": "dflash", "general.name": "Qwen4 DFlash2 Q8_0",
        "general.file_type": 7, "general.quantization_version": 2,
        "tokenizer.ggml.mask_token_id": draft["mask_token_id"],
        "dflash.context_length": cfg["max_position_embeddings"],
        "dflash.embedding_length": cfg["hidden_size"],
        "dflash.feed_forward_length": cfg["intermediate_size"],
        "dflash.block_count": cfg["num_hidden_layers"],
        "dflash.attention.head_count": cfg["num_attention_heads"],
        "dflash.attention.head_count_kv": cfg["num_key_value_heads"],
        "dflash.attention.layer_norm_rms_epsilon": cfg["rms_norm_eps"],
        "dflash.attention.sliding_window": cfg["sliding_window"],
        "dflash.attention.sliding_window_pattern": [x == "sliding_attention" for x in cfg["layer_types"]],
        "dflash.attention.causal": True,
        "dflash.rope.freq_base": float(cfg["rope_theta"]),
        "dflash.rope.dimension_count": cfg["head_dim"],
        "dflash.rope.dimension_sections": [cfg["head_dim"] // 2, 0, 0, 0],
        # The checkpoint names layer outputs. llama.cpp captures inputs of the following layers.
        "dflash.target_layers": [i + 1 for i in draft["target_layer_ids"]],
    }
    for k in ("block_size", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k"):
        fields["dflash." + k] = draft[k]
    return [entry(k, v) for k, v in fields.items()]


def write_tensor(src, out, length, q8):
    # Keep peak host memory bounded, including the two large selector tables.
    while length:
        amount = min(length, 4 << 20)
        raw = src.read(amount)
        if len(raw) != amount:
            raise EOFError("Truncated BF16 tensor")
        weights = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
        if not np.isfinite(weights).all():
            raise ValueError("Invalid BF16 tensor")
        if q8:
            blocks = weights.reshape(-1, 32)
            scale = np.max(np.abs(blocks), axis=1) / 127
            quant = np.rint(blocks / np.where(scale > 0, scale, 1)[:, None]).astype("i1")
            packed = np.empty((len(scale), 34), dtype="i1")
            packed[:, :2] = scale.astype("<f2").view("i1").reshape(-1, 2)
            packed[:, 2:] = quant
            packed.tofile(out)
        else:
            weights.tofile(out)
        length -= amount


def prepare(src, out, entries):
    tensors = json.loads(src.read(scalar(src, "Q")))
    tensors.pop("__metadata__", None)
    data_start = src.tell()
    names = NAMES | {f"layers.{i}.{k}": f"blk.{i}.{v}" for i in range(5) for k, v in LAYER.items()}
    if tensors.keys() != names.keys():
        raise ValueError("Unexpected tensor names")
    out.write(b"GGUF" + pack("IQQ", 3, len(tensors), len(entries)))
    out.writelines(entries)
    offset = 0
    for key, tensor in tensors.items():
        shape = tensor["shape"]
        start, end = tensor["data_offsets"]
        q8 = len(shape) == 2
        if tensor["dtype"] != "BF16" or end - start != np.prod(shape) * 2 or shape[-1] % 32:
            raise ValueError(key)
        out.write(string(names[key]) + pack("I", len(shape)) + pack("Q" * len(shape), *shape[::-1]))
        out.write(pack("IQ", 8 if q8 else 0, offset))
        size = (end - start) // 64 * 34 if q8 else (end - start) * 2
        offset += (size + 31) & ~31
    out.write(bytes(-out.tell() % 32))
    base = out.tell()
    for tensor in tensors.values():
        start, end = tensor["data_offsets"]
        src.seek(data_start + start)
        write_tensor(src, out, end - start, len(tensor["shape"]) == 2)
        out.write(bytes(-out.tell() % 32))
    if out.tell() - base != offset:
        raise ValueError("GGUF tensor offsets disagree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, default=DRAFT)
    parser.add_argument("--target", type=Path, default=IQ3 if IQ3.is_file() else UD)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    if args.out.suffix.lower() != ".gguf" or args.out.exists():
        parser.error(f"Expected a new .gguf output file: {args.out}")
    if not args.target.is_file():
        parser.error(f"Use --target to specify the Qwen4 GGUF first shard: {args.target}")
    for name in ("config.json", "model.safetensors"):
        if not (args.draft / name).is_file():
            parser.error(f"Missing DFlash2 file: {args.draft / name}")
    cfg = json.loads((args.draft / "config.json").read_text(encoding="utf8"))
    entries = metadata(cfg) + tokenizer(args.target)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            with (args.draft / "model.safetensors").open("rb") as src:
                prepare(src, out, entries)
            out.close()
            tmp.rename(args.out)
        finally:
            out.close()
            tmp.unlink(missing_ok=True)
    print(args.out, args.out.stat().st_size)


if __name__ == "__main__":
    main()
