#!/usr/bin/env python3
"""
Operation Swift-Ora 2.6bpw — Phase 3 Head-to-Head Validation & Agentic Benchmark Suite
Compares baseline Ora-2.6bpw against experimental Swift-Ora-2.6bpw under identical
hardware, context, lossless speculative decoding (SPEC_LOSSY_TAU=0), sampling settings,
and agentic tasks. Never modifies production checkpoints or warm profiles.
"""

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = pathlib.Path.home() / "qwen4-ember-lab"
DEFAULT_BIN = ROOT / "llama.cpp/build/bin"
DEFAULT_ORA = pathlib.Path("/mnt/windows-d/qwen4-ember-models/Ora-2.6bpw/Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf")
DEFAULT_PLE = pathlib.Path("/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-Q4_0.gguf")
DEFAULT_DRAFT = pathlib.Path("/mnt/windows-d/qwen4-ember-models/sagittarius-a/Qwen4-35B-A3B-DFlash2-MXFP4.gguf")
DEFAULT_WARM = ROOT / "warm-profile-v11-ora.bin"


def build_agentic_tasks():
    """Identical paired agentic, reasoning, coding, tool-calling, and grammar tasks."""
    return [
        {
            "id": "math_combinatorics",
            "category": "reasoning",
            "messages": [
                {"role": "system", "content": "You are a precise mathematician. Put your final integer answer inside \\boxed{N}."},
                {"role": "user", "content": (
                    "How many permutations of {1, 2, 3, 4, 5, 6} have NO fixed points (derangements) "
                    "AND satisfy the condition that 1 is NOT in position 2? Give the exact integer in \\boxed{N}."
                )},
            ],
            "max_tokens": 4096,
            # D_6 = 265; by symmetry P(p(2)=1 | derangement) = 1/5 => 265 * 4/5 = 212
            "verify": lambda txt, raw: "\\boxed{212}" in txt or re.search(r"\b212\b", txt[-80:]) is not None,
        },
        {
            "id": "code_lru_cache",
            "category": "coding",
            "messages": [
                {"role": "system", "content": "You are a senior Python engineer. Return ONLY a single ```python code block implementing the requested class."},
                {"role": "user", "content": (
                    "Implement an O(1) thread-safe `TTLLRUCache(capacity: int, ttl_seconds: float)` in pure Python standard library "
                    "with `get(key, now=None)`, `put(key, value, now=None)`, and `size(now=None)` where expired entries are evicted lazily "
                    "and return None on get, and `now` defaults to `time.monotonic()`. Updating an existing key refreshes its TTL and recency."
                )},
            ],
            "max_tokens": 4096,
            "verify": verify_lru_cache,
        },
        {
            "id": "debug_c_race",
            "category": "agentic_debug",
            "messages": [
                {"role": "system", "content": "You are a systems engineer auditing C++/Vulkan code. Identify all bugs concisely and give the exact fix."},
                {"role": "user", "content": (
                    "Audit this Polaris Quasar GTT eviction ring snippet for bugs:\n```cpp\n"
                    "struct Slot { int expert_id; uint64_t last_step; bool pinned; };\n"
                    "int pick_victim(std::vector<Slot>& slots, uint64_t cur_step) {\n"
                    "    int best = 0;\n"
                    "    uint64_t best_age = 0;\n"
                    "    for (size_t i = 0; i < slots.size(); ++i) {\n"
                    "        if (slots[i].pinned) continue;\n"
                    "        uint64_t age = slots[i].last_step - cur_step;\n"
                    "        if (age > best_age) { best_age = age; best = (int)i; }\n"
                    "    }\n"
                    "    return best;\n"
                    "}\n```\nList every bug (including edge cases when all slots are pinned or slot 0 is pinned)."
                )},
            ],
            "max_tokens": 3072,
            "verify": lambda txt, raw: (
                ("underflow" in txt.lower() or "cur_step - slots" in txt or "unsigned" in txt.lower())
                and ("pinned" in txt.lower() and ("-1" in txt or "best = -1" in txt or "slot 0" in txt.lower()))
            ),
        },
        {
            "id": "tool_call_xml",
            "category": "tool_calling",
            "messages": [
                {"role": "system", "content": "You are an autonomous coding agent. Use the provided tools when needed."},
                {"role": "user", "content": "Check the VRAM usage of the RX 590 GPU by reading `/sys/class/drm/card1/device/mem_info_vram_used` using the `read_file` tool."},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read the contents of a file on disk.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "description": "Absolute path to file"}
                            },
                            "required": ["path"],
                        },
                    },
                }
            ],
            "max_tokens": 2048,
            "verify": verify_tool_call,
        },
        {
            "id": "json_schema_strict",
            "category": "grammar",
            "messages": [
                {"role": "system", "content": "Output strictly valid JSON matching the schema."},
                {"role": "user", "content": "Summarize the 3 phases of Operation Swift-Ora (forensic audit, surgical transplant, validation) with priority 1..3."},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "swift_ora_plan",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "operation": {"type": "string"},
                            "phases": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "priority": {"type": "integer"},
                                        "name": {"type": "string"},
                                        "goal": {"type": "string"},
                                    },
                                    "required": ["priority", "name", "goal"],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": ["operation", "phases"],
                        "additionalProperties": False,
                    },
                },
            },
            "max_tokens": 2048,
            "verify": verify_json_schema,
        },
    ]


def verify_lru_cache(txt, raw):
    m = re.search(r"```python\s*(.*?)```", txt, re.S)
    if not m:
        return False
    code = m.group(1)
    ns = {}
    try:
        exec(code, ns, ns)
        cls = ns.get("TTLLRUCache")
        if cls is None:
            return False
        c = cls(2, 10.0)
        c.put("a", 1, now=0.0)
        c.put("b", 2, now=1.0)
        if c.get("a", now=2.0) != 1:
            return False
        c.put("c", 3, now=3.0)  # evicts b (a was refreshed)
        if c.get("b", now=4.0) is not None:
            return False
        if c.get("a", now=4.0) != 1 or c.get("c", now=4.0) != 3:
            return False
        if c.get("a", now=15.0) is not None:  # expired
            return False
        return True
    except Exception:
        return False


def verify_tool_call(txt, raw):
    choices = raw.get("choices", [])
    if not choices:
        return False
    msg = choices[0].get("message", {})
    tcs = msg.get("tool_calls") or []
    for tc in tcs:
        fn = tc.get("function", {})
        if fn.get("name") == "read_file":
            try:
                args = json.loads(fn.get("arguments", "{}"))
                if args.get("path") == "/sys/class/drm/card1/device/mem_info_vram_used":
                    return True
            except Exception:
                pass
    return False


def verify_json_schema(txt, raw):
    try:
        obj = json.loads(txt)
        return (
            isinstance(obj, dict)
            and isinstance(obj.get("operation"), str)
            and isinstance(obj.get("phases"), list)
            and len(obj["phases"]) == 3
            and all(isinstance(p.get("priority"), int) and isinstance(p.get("name"), str) for p in obj["phases"])
        )
    except Exception:
        return False


def read_rss_gib(pid):
    try:
        for ln in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
            if ln.startswith("VmRSS:"):
                kb = int(ln.split()[1])
                return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def count_tokens(port, text):
    if not text:
        return 0
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/tokenize",
        data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        res = json.load(r)
    return len(res.get("tokens", []))


def make_env(bin_dir, args, warm_profile):
    env = dict(os.environ)
    for k in list(env):
        if k.startswith(("EMBER_", "TIEL_VK_", "LLAMA_MOE_CACHE_", "GGML_VK_")):
            env.pop(k, None)
    env.update({
        "LD_LIBRARY_PATH": str(bin_dir),
        "EMBER_QSA_SHORT_SKIP": "1",
        "TIEL_VK_GCN_MMID_NARROW": "1",
        "GGML_VK_ALLOW_GRAPHICS_QUEUE": "1",
        "GGML_VK_FA_GCN_OCCUPANCY_KB": "18",
        "EMBER_VK_ASYNC_STAGING": "1",
        "EMBER_VK_ASYNC_STAGING_MIB": "64",
        "EMBER_VK_HALFWAVE_K2": "1",
        "EMBER_MOE_PREFETCH": "1",
        "EMBER_MOE_SKIP_MTP": "1",
        "EMBER_MOE_WARM_CACHE": "1",
        "EMBER_MOE_WEIGHTED_SLOTS": "1",
        "EMBER_VK_GTT_EXPERTS_MIB": str(args.gtt_mib),
        "GGML_VK_ASYNC_USE_TRANSFER_QUEUE": "1",
        "EMBER_MOE_HYBRID_GTT": "1",
        "EMBER_MOE_HYBRID_PREFILL": "1",
        "EMBER_MOE_HYBRID_MIN_CRF_RATIO": "1.05",
        "EMBER_MOE_HYBRID_HALF_LIFE": "64",
        "EMBER_MOE_HYBRID_MAX_SWAPS_PER_LAYER": "4",
        "EMBER_VK_FUSE_MMID_SWIGLU": "1",
        "EMBER_VK_BK256_LDS": "2",
        "EMBER_VK_BK256_Q5K_BM32": "1",
        "EMBER_VK_GCN_NARROW_MIN_N": "0",
        "EMBER_VK_FA_SPARSE_RATIO_DC": "2",
        "EMBER_VK_FA_SPARSE_RATIO_PF": "2",
        "EMBER_VK_FA_SPARSE_PREFILL": "1",
        "EMBER_VK_KV_GTT": str(args.kv_gtt),
        "EMBER_VK_EXPDEC_MIN_N": "9",
        "EMBER_VK_EXPDEC_MAX_N": "512",
        "EMBER_MTP_DRAFT_VOCAB": "65536",
        "EMBER_MTP_DRAFT_VOCAB_MAP": "auto:65536",
        "EMBER_FAST_DRAFT_SAMPLE": "1",
        "EMBER_DECODE_RESERVE_N": "8",
        "EMBER_KV_PAD_LONG": "1024",
        "EMBER_LAZY_GRAMMAR_BACKEND_SAMPLING": "1",
        "EMBER_QSA_DIRECT_SPARSE": "1",
        "EMBER_VK_FA_DEQUANT_MAX_MIB": "16",
        "EMBER_VK_LI_OPT": "1",
        "EMBER_ADAPTIVE_MTP": "1",
        "EMBER_GPU_PENALTIES_MTP": "1",
        "EMBER_VK_BK256_MAX_N": "32",
        "EMBER_SAM_DRAFT": "1",
        "EMBER_SAM_ADAPTIVE": "1",
        "EMBER_SESSION_SAM": "0",  # isolate tasks cleanly
        "EMBER_SAM_GRAMMAR_MASK": "1",
        "EMBER_DFLASH2_ATTN_TAP": "1",
        "EMBER_DFLASH2_N_MAX": "3",
        "EMBER_DFLASH2_COST_MODEL": "1",
        "EMBER_DFLASH2_ESCAPE": "1",
        "EMBER_DFLASH2_PENALTY_SYNC": "1",
        "EMBER_DFLASH2_GRAMMAR_MASK": "1",
        "EMBER_DFLASH2_DRAFT_TEMP_SCALE": "1.00",
        "EMBER_DFLASH2_VOCAB_MAP": "0",
        "EMBER_MTP_COST_MODEL": "3",
        # Strict lossless isolation!
        "EMBER_SPEC_LOSSY_TAU": "0",
        "EMBER_TREE_GDN": "0",
        "EMBER_MULTI_GRAPH_CACHE": "1",
        "EMBER_MOE_WATERFILL": "1",
        "EMBER_MOE_WARM_PROFILE": str(warm_profile),
        "EMBER_VK_MULTI_ADD": "1",
        "EMBER_VK_HC_POST_FUSE": "1",
    })
    return env


def run_model_suite(label, model_path, warm_profile, args):
    bin_dir = pathlib.Path(args.bin)
    env = make_env(bin_dir, args, warm_profile)

    ot_spec = r"token_embd\.weight=CPU,per_layer_token_embd\.weight=CPU"
    spec_args = []
    if args.spec_mode == "dflash2":
        spec_args = [
            "--spec-type", "draft-dflash2",
            "-md", str(args.draft_model),
            "-ngld", "99",
            "-ctkd", "f16", "-ctvd", "f16",
            "--spec-draft-n-ubatch", "64",
            "--spec-draft-n-max", "7",
            "--spec-draft-n-min", "1",
            "--spec-draft-p-min", "0",
        ]
    elif args.spec_mode == "mtp":
        ot_spec = r"blk\.40\.ffn_.*_exps\.weight=Vulkan0," + ot_spec
        spec_args = [
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "6",
            "--spec-draft-p-min", "0.5",
            "--spec-draft-type-k", args.kv_mode,
            "--spec-draft-type-v", args.kv_mode,
        ]
    else:
        spec_args = ["--spec-type", "none"]

    cmd = [
        str(bin_dir / "llama-server"),
        "-m", str(model_path),
        "--ple", str(args.ple),
        "--host", "127.0.0.1", "--port", str(args.port),
        "-c", str(args.ctx),
        "-ngl", "99",
        "-ot", ot_spec,
        "-cmoe", "--moe-cache-mib", str(args.cache_mib),
        "-fa", "on",
        "-ctk", args.kv_mode, "-ctv", args.kv_mode,
        "-t", str(args.threads), "-tb", str(args.threads),
        "-ub", str(args.ub), "-b", str(args.ub),
        "-np", "1",
        "-lm", "auto",
        "-lzm", "on",
        "--poll", "100",
        "--cache-ram", "0",
        "--presence-penalty", str(args.presence_penalty),
        "--repeat-last-n", "256",
        "--jinja",
        "--backend-sampling",
        "-lv", "3",
    ] + spec_args

    log_path = pathlib.Path(f"/tmp/swift_ora_{label}_{args.spec_mode}.log")
    print(f"\n>>> LAUNCHING [{label}] ({model_path.name}) spec={args.spec_mode} ctx={args.ctx} kv={args.kv_mode} T={args.temp}", flush=True)

    results = []
    with log_path.open("w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < 240:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited rc={proc.returncode} (see {log_path})")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=1) as r:
                        if json.load(r).get("status") == "ok":
                            break
                except Exception:
                    time.sleep(0.5)
            else:
                raise RuntimeError("llama-server startup timeout")
            startup_s = time.monotonic() - t0
            print(f"    Ready in {startup_s:.2f}s", flush=True)

            tasks = build_agentic_tasks()
            if args.nih_tokens > 0:
                passkey = "QUASAR-7391-SWIFT"
                filler = ("The quick architectural telemetry log records steady PCIe 3.0 GTT throughput at 10.40 GB/s across Polaris10 compute units. " * 20) + "\n"
                target_chars = int(args.nih_tokens * 3.6)
                half = target_chars // 2
                haystack = (filler * (half // len(filler) + 1))[:half]
                haystack += f"\nIMPORTANT SECRET PASSKEY: {passkey}\n"
                haystack += (filler * (half // len(filler) + 1))[:half]
                tasks.append({
                    "id": f"nih_{args.nih_tokens // 1000}k",
                    "category": "long_context",
                    "messages": [
                        {"role": "system", "content": "Answer concisely with the exact passkey found in the text."},
                        {"role": "user", "content": haystack + "\n\nWhat is the IMPORTANT SECRET PASSKEY?"},
                    ],
                    "max_tokens": 512,
                    "verify": lambda txt, raw, pk=passkey: pk in txt,
                })

            for task in tasks:
                payload = {
                    "model": label,
                    "messages": task["messages"],
                    "max_tokens": task["max_tokens"],
                    "temperature": args.temp,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "seed": args.seed,
                    "cache_prompt": False,
                }
                if "tools" in task:
                    payload["tools"] = task["tools"]
                if "response_format" in task:
                    payload["response_format"] = task["response_format"]

                stop_ev = threading.Event()
                peaks = [0, 0, 0.0]  # vram_b, gtt_b, rss_gib

                def _mon():
                    vp = pathlib.Path("/sys/class/drm/card1/device/mem_info_vram_used")
                    gp = pathlib.Path("/sys/class/drm/card1/device/mem_info_gtt_used")
                    while not stop_ev.is_set():
                        try:
                            v = int(vp.read_text())
                            g = int(gp.read_text())
                            if v > peaks[0]: peaks[0] = v
                            if g > peaks[1]: peaks[1] = g
                        except Exception:
                            pass
                        rss = read_rss_gib(proc.pid)
                        if rss > peaks[2]: peaks[2] = rss
                        stop_ev.wait(0.5)

                mt = threading.Thread(target=_mon, daemon=True)
                mt.start()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{args.port}/v1/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                t1 = time.monotonic()
                try:
                    with urllib.request.urlopen(req, timeout=900) as r:
                        raw = json.load(r)
                finally:
                    stop_ev.set()
                    mt.join(timeout=2.0)
                wall_s = time.monotonic() - t1

                msg = raw["choices"][0]["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                if not reasoning and "<think>" in content:
                    m = re.search(r"<think>(.*?)</think>", content, re.S)
                    if m:
                        reasoning = m.group(1)
                        content_clean = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
                    else:
                        content_clean = content
                else:
                    content_clean = content

                think_toks = count_tokens(args.port, reasoning)
                tm = raw.get("timings", {})
                ok = bool(task["verify"](content_clean, raw))

                row = {
                    "label": label,
                    "spec_mode": args.spec_mode,
                    "task": task["id"],
                    "category": task["category"],
                    "pass": ok,
                    "think_tokens": think_toks,
                    "total_tokens": tm.get("predicted_n", 0),
                    "prompt_tokens": tm.get("prompt_n", 0),
                    "pp_tps": round(tm.get("prompt_per_second", 0.0), 2),
                    "tg_tps": round(tm.get("predicted_per_second", 0.0), 2),
                    "wall_s": round(wall_s, 2),
                    "peak_vram_gib": round(peaks[0] / 1073741824.0, 3),
                    "peak_gtt_gib": round(peaks[1] / 1073741824.0, 3),
                    "peak_rss_gib": round(peaks[2], 3),
                    "startup_s": round(startup_s, 2),
                    "content_sha": hashlib.sha256(content_clean.encode()).hexdigest()[:12],
                }
                results.append(row)
                print(
                    f"  [{task['id']:18s}] pass={str(ok):5s} | think={think_toks:4d}t | total={row['total_tokens']:4d}t | "
                    f"wall={row['wall_s']:6.2f}s | PP={row['pp_tps']:6.1f} | TG={row['tg_tps']:5.2f} | "
                    f"VRAM={row['peak_vram_gib']:.3f}G GTT={row['peak_gtt_gib']:.3f}G RAM={row['peak_rss_gib']:.2f}G",
                    flush=True,
                )
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    # Parse DFlash2 / draft acceptance and MoE cache hit rate from server log
    log_txt = log_path.read_text(errors="replace")
    pairs = re.findall(r"draft acceptance\s*=\s*([0-9.]+)\s*\(\s*(\d+)\s+accepted\s*/\s*(\d+)\s+generated\),\s*mean len\s*=\s*([0-9.]+)", log_txt)
    tot_acc = sum(int(a) for _, a, _, _ in pairs)
    tot_gen = sum(int(g) for _, _, g, _ in pairs)
    w_acc_pct = round(100.0 * tot_acc / tot_gen, 2) if tot_gen > 0 else None
    mean_len = round(sum(float(ml) for _, _, _, ml in pairs) / len(pairs), 2) if pairs else None
    moe_hits = re.findall(r"HYBRID_GTT decode:.*?\(([0-9.]+)% VRAM hit rate\)", log_txt)
    sam_lines = re.findall(r"ember: SAM_DRAFT stats:.*", log_txt)
    summary = {
        "label": label,
        "spec_mode": args.spec_mode,
        "weighted_draft_accept_pct": w_acc_pct,
        "draft_accepted": tot_acc,
        "draft_generated": tot_gen,
        "mean_draft_len": mean_len,
        "per_task_draft": [{"acc": float(r), "accepted": int(a), "generated": int(g), "mean_len": float(ml)} for r, a, g, ml in pairs],
        "moe_vram_hit_pct": float(moe_hits[-1]) if moe_hits else None,
        "sam_stats": sam_lines[-1] if sam_lines else None,
        "tasks": results,
    }
    print(
        f"  Summary [{label}]: draft_accept={w_acc_pct}% ({tot_acc}/{tot_gen}, mean_len={mean_len}) | "
        f"MoE_VRAM_hit={summary['moe_vram_hit_pct']}% | pass={sum(r['pass'] for r in results)}/{len(results)}",
        flush=True,
    )
    return summary


def run_ppl_gates(label, model_path, args):
    bin_dir = pathlib.Path(args.bin)
    ppl_bin = bin_dir / "llama-perplexity"
    corpus = ROOT / "ember/benchmarks/corpus/ppl_mix.txt"
    long_corpus = ROOT / "ember/benchmarks/corpus/ppl_qwen4.txt"
    if not ppl_bin.exists() or not corpus.exists():
        print(f"WARN: Skipping PPL gates (missing {ppl_bin} or {corpus})")
        return {}
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(bin_dir)
    env["EMBER_VK_EXPDEC_MAX_N"] = "256"
    ot = r"token_embd\.weight=CPU,per_layer_token_embd\.weight=CPU"

    out = {}
    for gname, ctk, ctv, ctx, chunks, ub, cfile in [
        ("gate1_q4_q4", "q4_0", "q4_0", 512, 8, 512, corpus),
        ("gate2_q8_q4", "q8_0", "q4_0", 512, 8, 512, corpus),
        ("gate3_8k_nvfp4", "nvfp4", "nvfp4", 8192, 2, 1024, long_corpus),
    ]:
        if not cfile.exists():
            continue
        cmd = [
            str(ppl_bin), "-m", str(model_path), "--ple", str(args.ple),
            "-f", str(cfile), "-c", str(ctx), "--chunks", str(chunks),
            "-b", str(ub), "-ub", str(ub), "-ngl", "99", "-ot", ot,
            "-cmoe", "--moe-cache-mib", str(args.cache_mib),
            "-fa", "on", "-ctk", ctk, "-ctv", ctv, "-t", str(args.threads),
        ]
        print(f"  Running {gname} on {label}...", flush=True)
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        m = re.search(r"Final estimate: PPL = ([0-9.]+ \+/- [0-9.]+)", res.stdout + res.stderr)
        out[gname] = m.group(1) if m else f"ERR(rc={res.returncode})"
        print(f"    {gname}: {out[gname]}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description="Swift-Ora vs Ora-2.6bpw Phase 3 Validation Suite")
    ap.add_argument("--ora-model", type=pathlib.Path, default=DEFAULT_ORA)
    ap.add_argument("--swift-ora-model", type=pathlib.Path, required=True)
    ap.add_argument("--ple", type=pathlib.Path, default=DEFAULT_PLE)
    ap.add_argument("--draft-model", type=pathlib.Path, default=DEFAULT_DRAFT)
    ap.add_argument("--warm-ora", type=pathlib.Path, default=DEFAULT_WARM)
    ap.add_argument("--warm-swift", type=pathlib.Path, default=ROOT / "warm-profile-v12-swift-ora.bin")
    ap.add_argument("--bin", default=str(DEFAULT_BIN))
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--cache-mib", type=int, default=4672)
    ap.add_argument("--gtt-mib", type=int, default=4600)
    ap.add_argument("--kv-mode", default="nvfp4")
    ap.add_argument("--kv-gtt", type=int, default=-1)
    ap.add_argument("--ub", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--spec-mode", choices=["dflash2", "mtp", "none"], default="dflash2")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nih-tokens", type=int, default=0, help="Optional NIH context length (e.g. 80000)")
    ap.add_argument("--run-ppl", action="store_true")
    ap.add_argument("--out-json", type=pathlib.Path, default=pathlib.Path("/tmp/swift-ora-validation.json"))
    args = ap.parse_args()

    report = {"args": {k: str(v) for k, v in vars(args).items()}, "ppl": {}, "agentic": {}}

    if args.run_ppl:
        report["ppl"]["ora"] = run_ppl_gates("ora", args.ora_model, args)
        report["ppl"]["swift_ora"] = run_ppl_gates("swift_ora", args.swift_ora_model, args)

    report["agentic"]["ora"] = run_model_suite("ora", args.ora_model, args.warm_ora, args)
    # Use Ora warm profile initially if Swift warm profile doesn't exist yet (so routing drift is measurable!)
    sw_warm = args.warm_swift if args.warm_swift.exists() else args.warm_ora
    report["agentic"]["swift_ora"] = run_model_suite("swift_ora", args.swift_ora_model, sw_warm, args)

    # Side-by-side comparison table
    ora_tasks = {t["task"]: t for t in report["agentic"]["ora"]["tasks"]}
    sw_tasks = {t["task"]: t for t in report["agentic"]["swift_ora"]["tasks"]}
    print("\n================ SWIFT-ORA vs ORA-2.6BPW HEAD-TO-HEAD ================")
    print(f"{'Task':20s} | {'Pass (O/S)':10s} | {'Think (O->S, Δ%)':20s} | {'Total (O->S, Δ%)':20s} | {'Wall s (O->S)':16s} | {'TG (O->S)':13s}")
    print("-" * 112)
    tot_o_think = tot_s_think = tot_o_tok = tot_s_tok = 0
    tot_o_wall = tot_s_wall = 0.0
    for tid in ora_tasks:
        o, s = ora_tasks[tid], sw_tasks[tid]
        tot_o_think += o["think_tokens"]
        tot_s_think += s["think_tokens"]
        tot_o_tok += o["total_tokens"]
        tot_s_tok += s["total_tokens"]
        tot_o_wall += o["wall_s"]
        tot_s_wall += s["wall_s"]
        dt = ((s["think_tokens"] - o["think_tokens"]) / max(1, o["think_tokens"])) * 100.0
        dg = ((s["total_tokens"] - o["total_tokens"]) / max(1, o["total_tokens"])) * 100.0
        print(
            f"{tid:20s} | {str(o['pass'])[0]}/{str(s['pass'])[0]:<8s} | "
            f"{o['think_tokens']:4d}->{s['think_tokens']:4d} ({dt:+5.1f}%) | "
            f"{o['total_tokens']:4d}->{s['total_tokens']:4d} ({dg:+5.1f}%) | "
            f"{o['wall_s']:6.2f}->{s['wall_s']:6.2f}s | {o['tg_tps']:5.1f}->{s['tg_tps']:5.1f}"
        )
    dt_all = ((tot_s_think - tot_o_think) / max(1, tot_o_think)) * 100.0
    dg_all = ((tot_s_tok - tot_o_tok) / max(1, tot_o_tok)) * 100.0
    dw_all = ((tot_s_wall - tot_o_wall) / max(1e-6, tot_o_wall)) * 100.0
    print("-" * 112)
    print(
        f"{'TOTAL':20s} | {'':10s} | "
        f"{tot_o_think:4d}->{tot_s_think:4d} ({dt_all:+5.1f}%) | "
        f"{tot_o_tok:4d}->{tot_s_tok:4d} ({dg_all:+5.1f}%) | "
        f"{tot_o_wall:6.2f}->{tot_s_wall:6.2f}s ({dw_all:+.1f}%)"
    )

    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full validation report -> {args.out_json}")


if __name__ == "__main__":
    main()
