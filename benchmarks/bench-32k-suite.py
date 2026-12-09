#!/usr/bin/env python3
import os, sys, json, time, hashlib, pathlib, subprocess, urllib.request, re

ROOT = pathlib.Path.home() / "qwen4-ember-lab"
MODEL = pathlib.Path("/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = MODEL.parent / "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
CORPUS = ROOT / "ember/benchmarks/corpus"
OUT_JSONL = ROOT / "bench-32k-results.jsonl"

PROMPTS = {
    "mix": (CORPUS / "ppl_mix.txt").read_text(),
    "long4k": (CORPUS / "ppl_qwen4.txt").read_text()[:18000],
    "code": (CORPUS / "eval_code.txt").read_text(),
}

def read_proc_io(pid):
    out = {}
    for ln in pathlib.Path(f"/proc/{pid}/io").read_text().splitlines():
        k, v = ln.split(":", 1)
        out[k.strip()] = int(v.strip())
    return out

def run_trial(cfg):
    label = cfg["label"]
    engine = cfg.get("engine", "patched")
    base = ROOT / ("baseline-bin-0002" if engine == "baseline" else "llama.cpp/build/bin")
    model = pathlib.Path(cfg.get("model", str(MODEL)))
    ple = cfg.get("ple", str(PLE))

    env = dict(os.environ)
    for k in list(env):
        if k.startswith(("EMBER_", "TIEL_VK_", "LLAMA_MOE_CACHE_", "GGML_VK_")):
            env.pop(k, None)
    env["LD_LIBRARY_PATH"] = str(base)
    env.update(cfg.get("env", {}))

    port = cfg.get("port", 8096)
    ctx = cfg.get("ctx", 32768)
    ub = cfg.get("ub", 1024)
    b = cfg.get("b", ub)
    cache = cfg.get("cache", 4096)
    threads = cfg.get("threads", 3)
    ctk = cfg.get("ctk", "q8_0")
    ctv = cfg.get("ctv", "q8_0")
    mtp = cfg.get("mtp", 2)
    dctk = cfg.get("dctk", None)
    dctv = cfg.get("dctv", None)
    poll = cfg.get("poll", None)
    extra = cfg.get("extra", [])

    args = [
        str(base / "llama-server"),
        "-m", str(model),
    ]
    if ple:
        args += ["--ple", str(ple)]
    args += [
        "-c", str(ctx),
        "-ngl", "99",
        "-cmoe", "--moe-cache-mib", str(cache),
        "-fa", "on",
        "-ctk", ctk, "-ctv", ctv,
        "-t", str(threads), "-tb", str(threads),
        "-ub", str(ub), "-b", str(b),
        "-np", "1",
        "-lm", cfg.get("lm", "auto"),
        "-lzm", "on",
        "-ot", r"token_embd\.weight=CPU,per_layer_token_embd\.weight=CPU",
        "--host", "127.0.0.1", "--port", str(port),
        "-lv", "3",
    ]
    if mtp > 0:
        args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(mtp), "--spec-draft-p-min", "0"]
        if dctk:
            args += ["--spec-draft-type-k", dctk]
        if dctv:
            args += ["--spec-draft-type-v", dctv]
    if poll is not None:
        args += ["--poll", str(poll)]
    args += extra

    log_file = ROOT / f"log-32k-{label}.log"
    print(f"\n>>> START {label} (engine={engine}, ctx={ctx}, cache={cache}, ub={ub}, t={threads}, kv={ctk}/{ctv}, mtp={mtp}, env={cfg.get('env',{})})", flush=True)
    with log_file.open("w") as lf:
        proc = subprocess.Popen(args, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < 120:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited rc={proc.returncode}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                        if json.load(r).get("status") == "ok":
                            break
                except Exception:
                    time.sleep(0.5)
            else:
                raise RuntimeError("startup timeout")
            startup = time.monotonic() - t0

            work = cfg.get("work", [
                ("mix-warm", "mix", 32),
                ("mix-meas", "mix", 128),
                ("long4k-meas", "long4k", 128),
            ])

            rows = []
            for trial, pkey, n_pred in work:
                io0 = read_proc_io(proc.pid)
                body = {
                    "prompt": PROMPTS[pkey],
                    "n_predict": n_pred,
                    "temperature": 0,
                    "seed": 42,
                    "cache_prompt": False,
                    "ignore_eos": True,
                }
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/completion",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                t1 = time.monotonic()
                with urllib.request.urlopen(req, timeout=240) as r:
                    res = json.load(r)
                dt = time.monotonic() - t1
                io1 = read_proc_io(proc.pid)
                vram = int(pathlib.Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text())
                tm = res.get("timings", {})
                row = {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "label": label,
                    "trial": trial,
                    "engine": engine,
                    "ctx": ctx,
                    "cache": cache,
                    "ub": ub,
                    "threads": threads,
                    "kv": f"{ctk}/{ctv}",
                    "mtp": mtp,
                    "env": cfg.get("env", {}),
                    "startup_s": round(startup, 2),
                    "pp_n": tm.get("prompt_n", 0),
                    "pp_tps": round(tm.get("prompt_per_second", 0.0), 2),
                    "pp_ms": round(tm.get("prompt_ms", 0.0), 1),
                    "tg_n": tm.get("predicted_n", 0),
                    "tg_tps": round(tm.get("predicted_per_second", 0.0), 2),
                    "tg_ms": round(tm.get("predicted_ms", 0.0), 1),
                    "wall_s": round(dt, 2),
                    "read_mib": round((io1["read_bytes"] - io0["read_bytes"]) / 1048576.0, 1),
                    "vram_gib": round(vram / 1073741824.0, 2),
                    "sha256": hashlib.sha256(res.get("content", "").encode()).hexdigest()[:16],
                }
                rows.append(row)
                print(f"  {trial:12s} | PP={row['pp_tps']:6.2f} ({row['pp_n']}t) | TG={row['tg_tps']:5.2f} ({row['tg_n']}t) | read={row['read_mib']:5.1f}MiB | VRAM={row['vram_gib']:.2f}GiB | sha={row['sha256']}", flush=True)
        except Exception as e:
            print(f"  FAILED {label}: {e}", flush=True)
            rows = []
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    txt = log_file.read_text(errors="replace")
    moe_lines = [ln for ln in txt.splitlines() if "llama_moe_cache:" in ln or "draft acceptance" in ln or "free device memory" in ln or "Vulkan0 (" in ln]
    for ln in moe_lines[-6:]:
        print("  LOG:", ln.strip(), flush=True)
    with OUT_JSONL.open("a") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")

CONFIGS = {
    "base32k": {
        "label": "base32k",
        "engine": "baseline",
        "ctx": 32768, "cache": 4096, "ub": 1024, "threads": 3, "ctk": "q8_0", "ctv": "q8_0", "mtp": 2,
    },
    "p1-32k-q8-c4608-ub1024": {
        "label": "p1-32k-q8-c4608-ub1024",
        "engine": "patched",
        "ctx": 32768, "cache": 4608, "ub": 1024, "threads": 4, "ctk": "q8_0", "ctv": "q8_0", "dctk": "q8_0", "dctv": "q8_0", "mtp": 2, "poll": 100,
        "env": {
            "EMBER_QSA_SHORT_SKIP": "1",
            "TIEL_VK_GCN_MMID_NARROW": "1",
            "GGML_VK_ALLOW_GRAPHICS_QUEUE": "1",
            "GGML_VK_FA_GCN_OCCUPANCY_KB": "18",
        },
    },
    "p1-32k-q4-c4864-ub2048": {
        "label": "p1-32k-q4-c4864-ub2048",
        "engine": "patched",
        "ctx": 32768, "cache": 4864, "ub": 2048, "threads": 4, "ctk": "q4_0", "ctv": "q4_0", "dctk": "q4_0", "dctv": "q4_0", "mtp": 2, "poll": 100,
        "env": {
            "EMBER_QSA_SHORT_SKIP": "1",
            "TIEL_VK_GCN_MMID_NARROW": "1",
            "GGML_VK_ALLOW_GRAPHICS_QUEUE": "1",
            "GGML_VK_FA_GCN_OCCUPANCY_KB": "18",
        },
    },
    "p1-64k-q4-c4352-ub2048": {
        "label": "p1-64k-q4-c4352-ub2048",
        "engine": "patched",
        "ctx": 65536, "cache": 4352, "ub": 2048, "threads": 4, "ctk": "q4_0", "ctv": "q4_0", "dctk": "q4_0", "dctv": "q4_0", "mtp": 2, "poll": 100,
        "env": {
            "EMBER_QSA_SHORT_SKIP": "1",
            "TIEL_VK_GCN_MMID_NARROW": "1",
            "GGML_VK_ALLOW_GRAPHICS_QUEUE": "1",
            "GGML_VK_FA_GCN_OCCUPANCY_KB": "18",
        },
    },
    "p1-128k-q4-c3584-ub2048": {
        "label": "p1-128k-q4-c3584-ub2048",
        "engine": "patched",
        "ctx": 131072, "cache": 3584, "ub": 2048, "threads": 4, "ctk": "q4_0", "ctv": "q4_0", "dctk": "q4_0", "dctv": "q4_0", "mtp": 2, "poll": 100,
        "env": {
            "EMBER_QSA_SHORT_SKIP": "1",
            "TIEL_VK_GCN_MMID_NARROW": "1",
            "GGML_VK_ALLOW_GRAPHICS_QUEUE": "1",
            "GGML_VK_FA_GCN_OCCUPANCY_KB": "18",
        },
    },
}

if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(CONFIGS.keys())
    for n in names:
        run_trial(CONFIGS[n])
