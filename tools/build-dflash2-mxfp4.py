#!/usr/bin/env python3
"""
Convert any stock-compatible Qwen4-35B-A3B DFlash2 HuggingFace BF16 checkpoint
(e.g. OceanZ/Qwen4-35B-A3B-DFlash2, dari-ai/Qwen4-35B-A3B-DFlash2-Agent,
shunmoridev/Qwen4-35B-A3B-DFlash2-OnPolicy-Distill) into a 211.00 MiB MXFP4 GGUF
drop-in replacement for Sagittarius-A using gguf-surgical-quant.

Pure Python stdlib (no torch/numpy/transformers required).

Usage:
  python3 tools/build-dflash2-mxfp4.py \
    --repo OceanZ/Qwen4-35B-A3B-DFlash2 \
    --base /path/to/Qwen4-35B-A3B-DFlash2-MXFP4.gguf \
    --out  /path/to/oceanz-DFlash2-MXFP4.gguf
"""
import argparse
import json
import os
import struct
import subprocess
import tempfile
import time


def map_st_to_gguf(st_name: str) -> str:
    direct = {
        "hidden_norm.weight": "enc.output_norm.weight",
        "norm.weight": "output_norm.weight",
        "fc.weight": "fc.weight",
        "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
        "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
        "candidate_selector.successor_codebook": "selector_successor.weight",
    }
    if st_name in direct:
        return direct[st_name]
    if st_name.startswith("layers."):
        _, lid, rest = st_name.split(".", 2)
        sub = {
            "attention_conv.base_kernel": "attn_conv_base",
            "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
            "input_layernorm.weight": "attn_norm.weight",
            "post_attention_layernorm.weight": "ffn_norm.weight",
            "self_attn.q_proj.weight": "attn_q.weight",
            "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.v_proj.weight": "attn_v.weight",
            "self_attn.o_proj.weight": "attn_output.weight",
            "self_attn.q_norm.weight": "attn_q_norm.weight",
            "self_attn.k_norm.weight": "attn_k_norm.weight",
            "mlp.gate_proj.weight": "ffn_gate.weight",
            "mlp.up_proj.weight": "ffn_up.weight",
            "mlp.down_proj.weight": "ffn_down.weight",
            "mlp_conv.base_kernel": "ffn_conv_base",
            "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
        }
        if rest in sub:
            return f"blk.{lid}.{sub[rest]}"
    raise KeyError(f"Unmapped safetensors tensor: {st_name}")


def read_base_gguf_tensors(path: str) -> dict[str, tuple[tuple[int, ...], int]]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def skip_val(vt: int) -> None:
            if vt in (0, 1, 7):
                f.seek(1, 1)
            elif vt in (2, 3):
                f.seek(2, 1)
            elif vt in (4, 5, 6):
                f.seek(4, 1)
            elif vt in (10, 11, 12):
                f.seek(8, 1)
            elif vt == 8:
                rstr()
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in (0, 1, 7):
                    f.seek(cnt, 1)
                elif et in (2, 3):
                    f.seek(cnt * 2, 1)
                elif et in (4, 5, 6):
                    f.seek(cnt * 4, 1)
                elif et in (10, 11, 12):
                    f.seek(cnt * 8, 1)
                elif et == 8:
                    for _ in range(cnt):
                        rstr()

        for _ in range(n_kv):
            rstr()
            skip_val(struct.unpack("<I", f.read(4))[0])

        out = {}
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, _off = struct.unpack("<IQ", f.read(12))
            out[name] = (dims, ttype)
    return out


def safetensors_to_bf16_gguf(st_path: str, gguf_path: str, base_tensors: dict) -> None:
    dtype_map = {"BF16": 30, "F32": 0, "F16": 1}
    with open(st_path, "rb") as fin:
        hdr_len = struct.unpack("<Q", fin.read(8))[0]
        hdr = json.loads(fin.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len

        mapped = []
        for st_name, meta in hdr.items():
            if st_name == "__metadata__":
                continue
            gname = map_st_to_gguf(st_name)
            gdims = tuple(reversed(meta["shape"]))
            if gname not in base_tensors:
                raise KeyError(f"{gname} missing in base GGUF")
            bdims, _ = base_tensors[gname]
            if gdims != bdims:
                raise ValueError(f"Shape mismatch for {gname}: {gdims} != {bdims}")
            dt = meta["dtype"]
            if dt not in dtype_map:
                raise ValueError(f"Unsupported dtype {dt} for {st_name}")
            off0, off1 = meta["data_offsets"]
            mapped.append((gname, gdims, dtype_map[dt], off0, off1 - off0))

        if len(mapped) != len(base_tensors):
            raise ValueError(f"Expected {len(base_tensors)} tensors, got {len(mapped)}")
        mapped.sort(key=lambda x: x[0])

        align = 32
        header_buf = bytearray(b"GGUF")
        header_buf += struct.pack("<IQQ", 3, len(mapped), 0)
        cur_off = 0
        spans = []
        for gname, gdims, gtype, off0, nbytes in mapped:
            nb = gname.encode("utf-8")
            header_buf += struct.pack("<Q", len(nb)) + nb
            header_buf += struct.pack("<I", len(gdims))
            for d in gdims:
                header_buf += struct.pack("<Q", d)
            header_buf += struct.pack("<IQ", gtype, cur_off)
            spans.append((off0, nbytes))
            cur_off += ((nbytes + align - 1) // align) * align

        pad = (align - (len(header_buf) % align)) % align
        header_buf += b"\x00" * pad

        with open(gguf_path, "wb") as fout:
            fout.write(header_buf)
            for off0, nbytes in spans:
                fin.seek(data_start + off0)
                rem = nbytes
                while rem > 0:
                    chunk = fin.read(min(rem, 4 * 1024 * 1024))
                    fout.write(chunk)
                    rem -= len(chunk)
                tpad = (align - (nbytes % align)) % align
                if tpad:
                    fout.write(b"\x00" * tpad)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert HF DFlash2 BF16 checkpoint -> 211 MiB MXFP4 GGUF")
    ap.add_argument("--repo", default="OceanZ/Qwen4-35B-A3B-DFlash2", help="HuggingFace repo ID")
    ap.add_argument("--name", default="", help="general.name KV label (default: repo owner)")
    ap.add_argument("--base", default="/mnt/windows-d/qwen4-ember-models/sagittarius-a/Qwen4-35B-A3B-DFlash2-MXFP4.gguf",
                    help="Base Sagittarius-A MXFP4 GGUF (template for metadata & exact MXFP4/F32 layout)")
    ap.add_argument("--out", default="/mnt/windows-d/qwen4-ember-models/dflash2-arena/oceanz-DFlash2-MXFP4.gguf",
                    help="Output MXFP4 GGUF path")
    ap.add_argument("--surgical", default=os.path.expanduser("~/qwen4-ember-lab/swift-ora-exp/gguf-surgical-quant"),
                    help="Path to compiled gguf-surgical-quant binary")
    args = ap.parse_args()

    label = args.name or args.repo.split("/")[0].lower()
    base_tensors = read_base_gguf_tensors(args.base)
    print(f"Base layout verified: {len(base_tensors)} tensors from {args.base}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dflash2-mxfp4-") as tmp:
        st_path = os.path.join(tmp, "model.safetensors")
        bf16_gguf = os.path.join(tmp, "donor-bf16.gguf")
        url = f"https://huggingface.co/{args.repo}/resolve/main/model.safetensors"

        t0 = time.time()
        print(f"Downloading {url} ...")
        subprocess.check_call(["curl", "-fL", "--retry", "3", "--connect-timeout", "20", "-o", st_path, url])
        print(f"Downloaded {os.path.getsize(st_path)/1024/1024:.1f} MiB in {time.time()-t0:.1f}s")

        t1 = time.time()
        safetensors_to_bf16_gguf(st_path, bf16_gguf, base_tensors)
        print(f"Packed {len(base_tensors)} tensors -> BF16 GGUF in {time.time()-t1:.2f}s")

        t2 = time.time()
        manifest = os.path.splitext(args.out)[0] + ".manifest.tsv"
        subprocess.check_call([
            args.surgical,
            args.base,
            args.out,
            "--donor-bf16", bf16_gguf,
            "--transplant", ".*",
            "--policy", "match-base",
            "--set-kv", f"general.name={label}",
            "--manifest", manifest,
        ])
        print(f"DONE: {args.out} ({os.path.getsize(args.out)/1024/1024:.2f} MiB) in {time.time()-t2:.2f}s")


if __name__ == "__main__":
    main()
