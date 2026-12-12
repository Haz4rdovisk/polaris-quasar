#!/usr/bin/env python3
import os, sys, json, time, hashlib, pathlib, subprocess, threading, urllib.request, argparse

ROOT = pathlib.Path.home() / "qwen4-ember-lab"
DEFAULT_MODEL = pathlib.Path.home() / "models/Qwen4-ISTA-OPT/Qwen4-35B-A3B-ISTA-OPT-00001-of-00002.gguf"
DEFAULT_PLE = pathlib.Path("/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-Q4_0.gguf")
CORPUS = ROOT / "ember/benchmarks/corpus"
OUT_JSONL = ROOT / "bench-v4-results.jsonl"

PROMPTS = {
    "mix": (CORPUS / "ppl_mix.txt").read_text(),
    "long4k": (CORPUS / "ppl_qwen4.txt").read_text()[:18000],
    "full27k": (CORPUS / "ppl_qwen4.txt").read_text(),
    "long80k": ((CORPUS / "ppl_qwen4.txt").read_text() + "\n\n") * 3,
    "code": (CORPUS / "eval_code.txt").read_text(),
    "sam": (CORPUS / "eval_code_edit.txt").read_text(),
    "pt_think": (
        "<|im_start|>system\nVocê é um arquiteto de sistemas especialista em GPUs AMD Polaris e inferência LLM. "
        "Pense passo a passo e responda em português técnico preciso.<|im_end|>\n"
        "<|im_start|>user\nExplique em detalhes a diferença entre alocação de cache MoE uniforme vs water-filling marginal "
        "na RX 590 (8 GB GDDR5 + GTT PCIe 3.0) e proponha a fórmula de decisão para limitar o draft MTP quando a aceitação cai.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    ),
    "sam_loop": (
        "<|im_start|>system\nYou are a Three.js game engine developer refactoring Aetherblade. Reply in Portuguese with TypeScript code.<|im_end|>\n"
        "<|im_start|>user\nAqui está o arquivo atual de combate:\n```ts\n"
        "export class CombatSystem {\n"
        "  private comboCount = 0;\n"
        "  private stamina = 100;\n"
        "  private invulnerableTimer = 0;\n"
        "  update(dt: number) {\n"
        "    if (this.invulnerableTimer > 0) this.invulnerableTimer = Math.max(0, this.invulnerableTimer - dt);\n"
        "    if (this.stamina < 100) this.stamina = Math.min(100, this.stamina + 18 * dt);\n"
        "  }\n"
        "  triggerLightAttack() {\n"
        "    if (this.stamina < 15) return false;\n"
        "    this.stamina -= 15;\n"
        "    this.comboCount = (this.comboCount % 3) + 1;\n"
        "    return true;\n"
        "  }\n"
        "}\n```\nRefatore adicionando parry com janela de 180ms, posture break, hitstop e eventos de câmera sem repetir o código antigo desnecessariamente.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    ),
}

def read_proc_io(pid):
    out = {}
    for ln in pathlib.Path(f"/proc/{pid}/io").read_text().splitlines():
        k, v = ln.split(":", 1)
        out[k.strip()] = int(v.strip())
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--ple", default=str(DEFAULT_PLE))
    ap.add_argument("--bin", default=str(ROOT / "llama.cpp/build/bin"))
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--cache", type=int, default=4608)
    ap.add_argument("--gtt", type=int, default=6800)
    ap.add_argument("--ub", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctk", default="q4_0")
    ap.add_argument("--ctv", default="q4_0")
    ap.add_argument("--mtp", type=int, default=5)
    ap.add_argument("--pmin", default="0.5")
    ap.add_argument("--gpu-mtp", type=int, default=1)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--extra", default="")
    ap.add_argument("--trials", default="mix-warm:mix:32,mix-meas1:mix:128,mix-meas2:mix:128,long4k-meas:long4k:128")
    args = ap.parse_args()

    base = pathlib.Path(args.bin)
    env = dict(os.environ)
    for k in list(env):
        if k.startswith(("EMBER_", "TIEL_VK_", "LLAMA_MOE_CACHE_", "GGML_VK_")):
            env.pop(k, None)
    env.update({
        "LD_LIBRARY_PATH": str(base),
        "EMBER_QSA_SHORT_SKIP": "1",
        "TIEL_VK_GCN_MMID_NARROW": "1",
        "GGML_VK_ALLOW_GRAPHICS_QUEUE": "1",
        "GGML_VK_FA_GCN_OCCUPANCY_KB": "18",
        "EMBER_VK_ASYNC_STAGING": "1",
        "EMBER_VK_ASYNC_STAGING_MIB": "160",
        "EMBER_VK_HALFWAVE_K2": "1",
        "EMBER_MOE_PREFETCH": "1",
        "EMBER_MOE_SKIP_MTP": "1",
        "EMBER_MOE_WARM_CACHE": "1",
        "EMBER_MOE_WEIGHTED_SLOTS": "1",
        "EMBER_VK_GTT_EXPERTS_MIB": str(args.gtt),
        "GGML_VK_ASYNC_USE_TRANSFER_QUEUE": "1",
    })
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    ot_spec = r"token_embd\.weight=CPU,per_layer_token_embd\.weight=CPU"
    if args.gpu_mtp:
        ot_spec = r"blk\.40\.ffn_.*_exps\.weight=Vulkan0," + ot_spec

    cmd = [
        str(base / "llama-server"),
        "-m", args.model,
        "--ple", args.ple,
        "-c", str(args.ctx),
        "-ngl", "99",
        "-ot", ot_spec,
        "-cmoe", "--moe-cache-mib", str(args.cache),
        "-fa", "on",
        "-ctk", args.ctk, "-ctv", args.ctv,
        "-t", str(args.threads), "-tb", str(args.threads),
        "-ub", str(args.ub), "-b", str(args.ub),
        "-np", "1",
        "-lm", "auto",
        "-lzm", "on",
        "--poll", "100",
        "--cache-ram", "0",
        "--host", "127.0.0.1", "--port", str(args.port),
        "-lv", "3",
    ]
    if args.extra:
        import shlex
        cmd += shlex.split(args.extra)
    if args.mtp > 0:
        cmd += [
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(args.mtp),
            "--spec-draft-p-min", str(args.pmin),
            "--spec-draft-type-k", args.ctk,
            "--spec-draft-type-v", args.ctv,
        ]

    log_file = ROOT / f"log-v4-{args.label}.log"
    print(f">>> START {args.label} (ctx={args.ctx}, cache={args.cache}, gtt={args.gtt}, mtp={args.mtp}/{args.pmin}, gpu_mtp={args.gpu_mtp}, ub={args.ub})", flush=True)
    rows = []
    with log_file.open("w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < 180:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited rc={proc.returncode}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=1) as r:
                        if json.load(r).get("status") == "ok":
                            break
                except Exception:
                    time.sleep(0.5)
            else:
                raise RuntimeError("startup timeout")
            startup = time.monotonic() - t0

            for spec in args.trials.split(","):
                tname, pkey, n_pred_s = spec.split(":")
                n_pred = int(n_pred_s)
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
                    f"http://127.0.0.1:{args.port}/completion",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                stop_mon = threading.Event()
                peaks = [0, 0]
                def _mon():
                    vp = pathlib.Path("/sys/class/drm/card1/device/mem_info_vram_used")
                    gp = pathlib.Path("/sys/class/drm/card1/device/mem_info_gtt_used")
                    while not stop_mon.is_set():
                        try:
                            v = int(vp.read_text()); g = int(gp.read_text())
                            if v > peaks[0]: peaks[0] = v
                            if g > peaks[1]: peaks[1] = g
                        except Exception:
                            pass
                        stop_mon.wait(0.5)
                mt = threading.Thread(target=_mon, daemon=True)
                mt.start()
                t1 = time.monotonic()
                try:
                    with urllib.request.urlopen(req, timeout=900) as r:
                        res = json.load(r)
                finally:
                    stop_mon.set()
                    mt.join(timeout=2.0)
                dt = time.monotonic() - t1
                io1 = read_proc_io(proc.pid)
                vram = int(pathlib.Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text())
                gtt  = int(pathlib.Path("/sys/class/drm/card1/device/mem_info_gtt_used").read_text())
                peak_vram = max(vram, peaks[0])
                peak_gtt  = max(gtt, peaks[1])
                tm = res.get("timings", {})
                row = {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "label": args.label,
                    "trial": tname,
                    "ctx": args.ctx,
                    "cache": args.cache,
                    "gtt": args.gtt,
                    "ub": args.ub,
                    "kv": f"{args.ctk}/{args.ctv}",
                    "mtp": args.mtp,
                    "pmin": args.pmin,
                    "gpu_mtp": args.gpu_mtp,
                    "startup_s": round(startup, 2),
                    "pp_n": tm.get("prompt_n", 0),
                    "pp_tps": round(tm.get("prompt_per_second", 0.0), 2),
                    "tg_n": tm.get("predicted_n", 0),
                    "tg_tps": round(tm.get("predicted_per_second", 0.0), 2),
                    "wall_s": round(dt, 2),
                    "read_mib": round((io1["read_bytes"] - io0["read_bytes"]) / 1048576.0, 1),
                    "vram_gib": round(vram / 1073741824.0, 2),
                    "gtt_gib": round(gtt / 1073741824.0, 2),
                    "peak_vram_gib": round(peak_vram / 1073741824.0, 3),
                    "peak_gtt_gib": round(peak_gtt / 1073741824.0, 3),
                    "sha256": hashlib.sha256(res.get("content", "").encode()).hexdigest()[:16],
                }
                rows.append(row)
                print(f"  {tname:12s} | PP={row['pp_tps']:6.2f} ({row['pp_n']}t) | TG={row['tg_tps']:5.2f} ({row['tg_n']}t) | read={row['read_mib']:5.1f}MiB | VRAM={row['vram_gib']:.2f}(pk {row['peak_vram_gib']:.3f})G | GTT={row['gtt_gib']:.2f}(pk {row['peak_gtt_gib']:.3f})G | sha={row['sha256']}", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    txt = log_file.read_text(errors="replace")
    for ln in [l for l in txt.splitlines() if any(k in l for k in ("llama_moe_cache:", "draft acceptance", "EMBER_VK_GTT", "Vulkan0 (", "HYBRID"))][-10:]:
        print("  LOG:", ln.strip(), flush=True)
    with OUT_JSONL.open("a") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")

if __name__ == "__main__":
    main()
