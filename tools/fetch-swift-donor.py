#!/usr/bin/env python3
"""
Operation Swift-Ora 2.6bpw — Streaming Selective Swift Donor Fetcher

Downloads ONLY the 100 verified Swift attention tensors via HTTP Range requests
(avoiding 13.4 GB GSQ or 71.8 GB BF16 full downloads!) and packs them into a valid,
self-contained GGUF donor file for `tools/gguf-surgical-quant`:

  --mode gsq  (--tier IQ2_S|Q2_K_XL|IQ3_XXS|IQ3_S) -> ~775 MB (IQ2_S), GSQ-RCO calibrated!
  --mode bf16                                      -> 2.56 GB, pure Swift BF16 (0 double-quant)!

Peak RAM < 64 MiB. Pure Python 3 standard library (no numpy/torch/huggingface_hub required).
"""

import argparse
import hashlib
import http.client
import json
import os
import re
import struct
import subprocess
import sys
import time
from urllib.parse import urlparse

GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36),
}

SWIFT_100_RE = re.compile(
    r"^blk\.([0-9]|[1-3][0-9])\.(attn_qkv_gate|ssm_out|attn_q|attn_k|attn_v|attn_output)\.weight$"
)

CURL_BIN = "curl.exe" if os.name == "nt" else "curl"


def curl_get(url):
    cmd = [CURL_BIN, "-4", "--http1.1", "-sSL", "--connect-timeout", "15", "--max-time", "60", url]
    for attempt in range(6):
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode == 0 and len(r.stdout) > 0:
            return r.stdout
        time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"GET failed: {url}")


def resolve_cdn(url):
    null_dev = "NUL" if os.name == "nt" else "/dev/null"
    cmd = [CURL_BIN, "-4", "--http1.1", "-sSI", "-L", "--connect-timeout", "15", "--max-time", "30",
           "-o", null_dev, "-w", "%{url_effective}", url]
    for attempt in range(5):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip().startswith("https://"):
            return r.stdout.strip()
        time.sleep(0.5 * (attempt + 1))
    return url


def fetch_range_exact(cdn_url, start, end, conn_box=None):
    expected = end - start + 1
    u = urlparse(cdn_url)
    path = u.path + (("?" + u.query) if u.query else "")
    for attempt in range(6):
        conn = conn_box[0] if conn_box is not None else None
        try:
            if conn is None:
                conn = http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=30)
            conn.request("GET", path, headers={"Range": f"bytes={start}-{end}"})
            resp = conn.getresponse()
            data = resp.read()
            if resp.status in (200, 206) and len(data) == expected:
                if conn_box is not None:
                    conn_box[0] = conn
                else:
                    conn.close()
                return data
            conn.close()
            if conn_box is not None:
                conn_box[0] = None
        except Exception:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            if conn_box is not None:
                conn_box[0] = None
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Range fetch failed: {cdn_url} [{start}-{end}]")


def stream_range_to_file(cdn_url, start, end, fout, sha, chunk_bytes=4 * 1024 * 1024, conn_box=None):
    pos = start
    while pos <= end:
        cend = min(end, pos + chunk_bytes - 1)
        data = fetch_range_exact(cdn_url, pos, cend, conn_box=conn_box)
        fout.write(data)
        sha.update(data)
        pos = cend + 1


class GGUFHeaderParser:
    def __init__(self, buf):
        self.buf = buf
        self.pos = 0

    def read(self, n):
        if self.pos + n > len(self.buf):
            raise EOFError("Header buffer too small")
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def u32(self): return struct.unpack("<I", self.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.read(8))[0]
    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", errors="replace")

    def skip_val(self, vt):
        fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if vt in fixed:
            val_bytes = self.read(fixed[vt])
            if vt == 4:
                return struct.unpack("<I", val_bytes)[0]
            return None
        if vt == 8:
            return self.string()
        if vt == 9:
            et = self.u32()
            length = self.u64()
            if et in fixed:
                self.read(length * fixed[et])
            elif et == 8:
                for _ in range(length):
                    slen = self.u64()
                    self.read(slen)
            else:
                for _ in range(length):
                    self.skip_val(et)
            return None
        raise ValueError(f"Unknown GGUF kv type {vt}")


def parse_remote_gguf_tensors(url):
    cdn = resolve_cdn(url)
    buf = fetch_range_exact(cdn, 0, 16 * 1024 * 1024 - 1)
    r = GGUFHeaderParser(buf)
    assert r.read(4) == b"GGUF"
    ver = r.u32()
    nt = r.u64()
    nkv = r.u64()
    align = 32
    for _ in range(nkv):
        k = r.string()
        vt = r.u32()
        v = r.skip_val(vt)
        if k == "general.alignment" and isinstance(v, int):
            align = v
    tensors = {}
    for _ in range(nt):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        gtype = r.u32()
        off = r.u64()
        _, blck, tsz = GGML_TYPES[gtype]
        nrows = 1
        for d in dims[1:]:
            nrows *= d
        nbytes = (dims[0] // blck) * tsz * nrows
        tensors[name] = {"dims": dims, "type_id": gtype, "offset": off, "nbytes": nbytes}
    data_off = ((r.pos + align - 1) // align) * align
    return cdn, data_off, align, tensors


def build_gguf_header(kv_str_pairs, tensor_specs, align=32):
    def enc_str(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensor_specs), len(kv_str_pairs))
    for k, v in kv_str_pairs:
        buf += enc_str(k) + struct.pack("<I", 8) + enc_str(v)
    off = 0
    for spec in tensor_specs:
        buf += enc_str(spec["name"])
        buf += struct.pack("<I", len(spec["dims"]))
        for d in spec["dims"]:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", spec["type_id"], off)
        off += ((spec["nbytes"] + align - 1) // align) * align
    pad0 = ((len(buf) + align - 1) // align) * align - len(buf)
    buf += b"\x00" * pad0
    return bytes(buf), off


def fetch_gsq_donor(tier, out_path):
    url = f"https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Swift-Qwen4-35B-A3B-GSQ-RCO-{tier}-00001-of-00002.gguf"
    print(f"Inspecting Swift GSQ-RCO-{tier} remote GGUF header...", flush=True)
    cdn, data_off, align, tensors = parse_remote_gguf_tensors(url)
    selected = sorted(n for n in tensors if SWIFT_100_RE.match(n))
    assert len(selected) == 100, f"Expected 100 Swift tensors, found {len(selected)}"

    specs = []
    for n in selected:
        t = tensors[n]
        specs.append({
            "name": n, "dims": t["dims"], "type_id": t["type_id"],
            "nbytes": t["nbytes"], "abs_off": data_off + t["offset"],
        })

    tot_bytes = sum(s["nbytes"] for s in specs)
    print(f"Selected 100 Swift attention tensors: {tot_bytes/1e6:.2f} MB (vs 13,386+ MB full shard!)", flush=True)
    hdr, _ = build_gguf_header([
        ("general.architecture", "qwen4exp"),
        ("general.name", f"Swift-Qwen4-35B-A3B-attn100-GSQ-{tier}"),
        ("swift_ora.source_repo", "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF"),
    ], specs, align=32)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    man_path = out_path + ".sha256.tsv"
    conn_box = [None]
    t0 = time.monotonic()
    done_bytes = 0
    with open(out_path, "wb") as fout, open(man_path, "w", encoding="utf-8") as fman:
        fout.write(hdr)
        fman.write("name\ttype\tnbytes\tsha256\n")
        for idx, s in enumerate(specs, 1):
            sha = hashlib.sha256()
            stream_range_to_file(cdn, s["abs_off"], s["abs_off"] + s["nbytes"] - 1, fout, sha, conn_box=conn_box)
            pad = ((s["nbytes"] + 31) // 32) * 32 - s["nbytes"]
            if pad:
                fout.write(b"\x00" * pad)
            done_bytes += s["nbytes"]
            tname = GGML_TYPES[s["type_id"]][0]
            fman.write(f"{s['name']}\t{tname}\t{s['nbytes']}\t{sha.hexdigest()}\n")
            if idx % 10 == 0 or idx == 100:
                dt = max(0.01, time.monotonic() - t0)
                print(f"  [{idx:3d}/100] {done_bytes/1e6:7.2f}/{tot_bytes/1e6:.2f} MB ({done_bytes/1e6/dt:.1f} MB/s)", flush=True)
    if conn_box[0]:
        conn_box[0].close()
    print(f"DONE -> {out_path} ({os.path.getsize(out_path):,} bytes) + {man_path}")


def fetch_bf16_donor(out_path, verify_against_gsq=True):
    repo = "ukisai/Swift-Qwen4-35B-A3B"
    print(f"Fetching safetensors index from {repo}...", flush=True)
    idx = json.loads(curl_get(f"https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json"))
    wm = idx["weight_map"]

    # Map the 100 GGUF attention tensors to exact HF safetensor names
    # Verified by Phase 1 forensic diff against Qwen/Qwen4-35B-A3B!
    plan = []
    needed_shards = set()
    for layer in range(40):
        pfx = f"model.language_model.layers.{layer}"
        if (layer + 1) % 4 == 0:
            # QSA sparse attention layers: 3, 7, 11, 15, 19, 23, 27, 31, 35, 39
            mapping = [
                (f"blk.{layer}.attn_q.weight",      [f"{pfx}.self_attn.q_proj.weight"], [2048, 8192]),
                (f"blk.{layer}.attn_k.weight",      [f"{pfx}.self_attn.k_proj.weight"], [2048, 512]),
                (f"blk.{layer}.attn_v.weight",      [f"{pfx}.self_attn.v_proj.weight"], [2048, 512]),
                (f"blk.{layer}.attn_output.weight", [f"{pfx}.self_attn.o_proj.weight"], [4096, 2048]),
            ]
        else:
            # Gated DeltaNet linear attention layers (30 layers):
            # qwen4exp.cpp merges [in_proj_qkv (8192 rows) | in_proj_z (4096 rows)] -> [2048, 12288]
            mapping = [
                (f"blk.{layer}.attn_qkv_gate.weight",
                 [f"{pfx}.linear_attn.in_proj_qkv.weight", f"{pfx}.linear_attn.in_proj_z.weight"],
                 [2048, 12288]),
                (f"blk.{layer}.ssm_out.weight",
                 [f"{pfx}.linear_attn.out_proj.weight"],
                 [4096, 2048]),
            ]
        for gname, hf_list, dims in mapping:
            for hf in hf_list:
                if hf not in wm:
                    raise KeyError(f"Expected HF tensor missing: {hf}")
                needed_shards.add(wm[hf])
            plan.append({
                "name": gname, "hf_names": hf_list, "dims": dims,
                "type_id": 30, "nbytes": dims[0] * dims[1] * 2,
            })

    assert len(plan) == 100
    print(f"Resolving {len(needed_shards)} safetensors shard headers...", flush=True)
    shard_cdn, shard_hdr = {}, {}
    for s in sorted(needed_shards):
        cdn = resolve_cdn(f"https://huggingface.co/{repo}/resolve/main/{s}")
        raw8 = fetch_range_exact(cdn, 0, 7)
        hlen = struct.unpack("<Q", raw8)[0]
        hraw = fetch_range_exact(cdn, 8, 8 + hlen - 1)
        shard_cdn[s] = cdn
        shard_hdr[s] = (8 + hlen, json.loads(hraw.decode("utf-8")))

    # Verify every single tensor's BF16 dtype and byte count before downloading!
    for item in plan:
        total_b = 0
        for hf in item["hf_names"]:
            s = wm[hf]
            _, h = shard_hdr[s]
            info = h[hf]
            assert info["dtype"] == "BF16", f"Expected BF16 on {hf}, got {info['dtype']}"
            total_b += info["data_offsets"][1] - info["data_offsets"][0]
        assert total_b == item["nbytes"], f"Byte mismatch on {item['name']}: {total_b} vs {item['nbytes']}"

    tot_bytes = sum(p["nbytes"] for p in plan)
    print(f"Verified all 100 Swift BF16 tensors (130 HF safetensors): {tot_bytes/1e9:.4f} GB (vs 71.79 GB full model!)", flush=True)

    hdr, _ = build_gguf_header([
        ("general.architecture", "qwen4exp"),
        ("general.name", "Swift-Qwen4-35B-A3B-attn100-BF16"),
        ("swift_ora.source_repo", repo),
    ], plan, align=32)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    man_path = out_path + ".sha256.tsv"
    conns = {s: [None] for s in needed_shards}
    sha_by_name = {}
    t0 = time.monotonic()
    done_bytes = 0

    with open(out_path, "wb") as fout, open(man_path, "w", encoding="utf-8") as fman:
        fout.write(hdr)
        fman.write("name\ttype\tnbytes\tsha256\n")
        for i, item in enumerate(plan, 1):
            sha = hashlib.sha256()
            for hf in item["hf_names"]:
                s = wm[hf]
                db, h = shard_hdr[s]
                o0, o1 = h[hf]["data_offsets"]
                stream_range_to_file(shard_cdn[s], db + o0, db + o1 - 1, fout, sha, conn_box=conns[s])
            pad = ((item["nbytes"] + 31) // 32) * 32 - item["nbytes"]
            if pad:
                fout.write(b"\x00" * pad)
            done_bytes += item["nbytes"]
            hd = sha.hexdigest()
            sha_by_name[item["name"]] = hd
            fman.write(f"{item['name']}\tBF16\t{item['nbytes']}\t{hd}\n")
            if i % 10 == 0 or i == 100:
                dt = max(0.01, time.monotonic() - t0)
                print(f"  [{i:3d}/100] {done_bytes/1e6:7.2f}/{tot_bytes/1e6:.2f} MB ({done_bytes/1e6/dt:.1f} MB/s)", flush=True)

    for cb in conns.values():
        if cb[0]:
            cb[0].close()

    if verify_against_gsq:
        print("Cross-verifying BF16 layout bit-for-bit against Swift-GSQ-RCO-IQ2_S (blk.3.attn_k & attn_v)...", flush=True)
        gsq_url = "https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
        cdn_g, doff_g, _, t_g = parse_remote_gguf_tensors(gsq_url)
        for check_t in ("blk.3.attn_k.weight", "blk.3.attn_v.weight"):
            tg = t_g[check_t]
            assert tg["type_id"] == 30
            raw = fetch_range_exact(cdn_g, doff_g + tg["offset"], doff_g + tg["offset"] + tg["nbytes"] - 1)
            hg = hashlib.sha256(raw).hexdigest()
            assert hg == sha_by_name[check_t], f"MISMATCH on {check_t}: {hg} vs {sha_by_name[check_t]}"
            print(f"  BIT-EXACT PASS: {check_t} SHA256={hg[:16]}...", flush=True)

    print(f"DONE -> {out_path} ({os.path.getsize(out_path):,} bytes) + {man_path}")


def main():
    ap = argparse.ArgumentParser(description="Streaming selective fetcher for the 100 Swift attention tensors")
    ap.add_argument("--mode", choices=["gsq", "bf16"], required=True)
    ap.add_argument("--tier", choices=["IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S"], default="IQ2_S")
    ap.add_argument("--out", required=True, help="Output donor GGUF path")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    if args.mode == "gsq":
        fetch_gsq_donor(args.tier, args.out)
    else:
        fetch_bf16_donor(args.out, verify_against_gsq=not args.no_verify)


if __name__ == "__main__":
    main()
