import argparse, json, math, os, re, subprocess, sys, time
from pathlib import Path
import requests

SCORIA_EXE = r"d:\Documents\My Project\scoria project\build\scoria.exe"
MODEL_DIR  = r"C:\models\qwen4-35b-a3b"
CACHE_DIR  = r"D:\scoria_cache"
DATA_PATH  = Path(r"d:\Documents\My Project\scoria project\bench_core300.json")
OUT_JSONL  = Path(r"d:\Documents\My Project\scoria project\bench_core300_results.jsonl")
PORT       = 18089

def start_server(port=PORT, max_cache_mib=7500):
    cmd = [
        SCORIA_EXE,
        "-m",
        rf"{MODEL_DIR}\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf",
        rf"{MODEL_DIR}\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf",
        "--backbone-hybrid-q4", "--lm-q4k",
        "--max-cache-mib", str(max_cache_mib),
        "--ctx", "8192",
        "--hot-cache", r"d:\Documents\My Project\scoria project\hot_experts.bin",
        "--expert-stripe", rf"{MODEL_DIR}\experts_soa_even.scpack", rf"{CACHE_DIR}\experts_soa_odd.scpack",
        "--q3s", rf"{MODEL_DIR}\experts_q3s_even.scpack", rf"{CACHE_DIR}\experts_q3s_odd.scpack",
        "--pool-b-q3s", "--hobbit-thresh", "0.0",
        "--prefill-shadow-max-cnt", "512", "--prefill-shadow-thresh", "0.0",
        "--dflash2", rf"{MODEL_DIR}\dflash2_bb_q4k.scdf2",
        "--dflash2-conf-thresh", "0.35",
        "--no-mtp-load", "--dflash2-governor", "0",
        "--asd-regret", "0.0",
        "--prefetch-markov", "--cache-policy", "least-stale", "--session-affinity",
        "--suffix-tree", "--pld-max-k", "16",
        "--think-budget", "2048",
        "--temp", "0.6", "--top-k", "20", "--top-p", "0.95",
        "--repeat-penalty", "1.08", "--presence-penalty", "0.4",
        "--seed", "42",
        "--prefix-cache-slots", "1",
        "--serve", str(port),
    ]
    log_path = Path(r"d:\Documents\My Project\scoria project\bench_core300_server.log")
    lf = open(log_path, "ab")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=r"d:\Documents\My Project\scoria project")
    url = f"http://127.0.0.1:{port}/v1/models"
    for _ in range(180):
        if proc.poll() is not None:
            raise RuntimeError(f"scoria --serve exited early rc={proc.returncode}; see {log_path}")
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                print(f"[runner] server ready on :{port}", flush=True)
                return proc, lf
        except Exception:
            pass
        time.sleep(1)
    proc.terminate()
    raise RuntimeError("server startup timeout")

def extract_last_boxed(text: str):
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + 7
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] in "{}":
            out.append(text[i : i + 2])
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None

def norm_math(s: str):
    if s is None:
        return ""
    s = s.strip()
    for a, b in [
        ("\\left", ""), ("\\right", ""), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"),
        ("\\,", ""), ("\\;", ""), ("\\!", ""), ("\\ ", ""), ("\\$", ""), ("$", ""),
        ("^\\circ", ""), ("°", ""), ("%", ""), ("\u2212", "-"), (" ", ""),
    ]:
        s = s.replace(a, b)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\frac([0-9])([0-9])", r"\\frac{\1}{\2}", s)
    s = s.rstrip(".")
    return s

def try_eval_num(s: str):
    s = norm_math(s)
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1))
    m = re.fullmatch(r"\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    m = re.fullmatch(r"-\\frac\{(\d+(?:\.\d+)?)\}\{(\d+(?:\.\d+)?)\}", s)
    if m and float(m.group(2)) != 0:
        return -float(m.group(1)) / float(m.group(2))
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", s)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    return None

def extract_pred(task: str, text: str):
    bx = extract_last_boxed(text)
    if task == "mmlu_pro":
        if bx:
            m = re.search(r"[A-J]", bx.upper())
            if m:
                return m.group(0)
        m = re.findall(r"(?:answer|choice|option)\s*(?:is|:)\s*\(?([A-J])\)?\b", text, re.I)
        if m:
            return m[-1].upper()
        m = re.findall(r"\b([A-J])\b", text[-40:])
        return m[-1].upper() if m else ""
    if task == "math500":
        return bx if bx is not None else text.strip().splitlines()[-1][:64] if text.strip() else ""
    if task == "bbh":
        return bx if bx is not None else (text.strip().splitlines()[-1].strip() if text.strip() else "")
    return bx or ""

def grade(task: str, pred: str, gold: str, prompt: str = ""):
    if task == "mmlu_pro":
        return pred.strip().upper() == gold.strip().upper()
    if task == "math500":
        np_, ng_ = norm_math(pred), norm_math(gold)
        if np_ == ng_ and np_ != "":
            return True
        if "\\text{i.e.}" in pred or "i.e." in np_.lower():
            tail = re.split(r"\\?i\.e\.?", np_, flags=re.I)[-1].strip(" ,;:")
            if tail == ng_ and tail != "":
                return True
        pred_no_unit = re.sub(r"\\text\{[^}]*\}", "", pred).strip()
        if norm_math(pred_no_unit) == ng_ and ng_ != "":
            return True
        if "=" in np_ and "=" not in ng_:
            rhs = np_.split("=")[-1].strip()
            if rhs == ng_ and rhs != "":
                return True
            pred_rhs = pred.split("=")[-1].strip()
            vp0, vg0 = try_eval_num(pred_rhs), try_eval_num(gold)
            if vp0 is not None and vg0 is not None and math.isfinite(vp0) and math.isfinite(vg0):
                return abs(vp0 - vg0) <= 1e-6 * max(1.0, abs(vg0))
        vp, vg = try_eval_num(pred_no_unit), try_eval_num(gold)
        if vp is not None and vg is not None and math.isfinite(vp) and math.isfinite(vg):
            return abs(vp - vg) <= 1e-6 * max(1.0, abs(vg))
        return False
    if task == "bbh":
        def clean_b(x):
            x = x.strip()
            for _ in range(3):
                x = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^}]*)\}", r"\1", x)
            x = x.replace("\\{", "{").replace("\\}", "}")
            x = x.replace("$", "").replace("`", "").strip().rstrip(".").lower()
            return re.sub(r"\s+", " ", x)
        p, g = clean_b(pred), clean_b(gold)
        if p == g and g != "":
            return True
        if p.strip("()") == g.strip("()") and g.strip("()") != "":
            return True
        if g in ("yes", "no") and p in ("plausible", "implausible"):
            return (g == "yes" and p == "plausible") or (g == "no" and p == "implausible")
        if re.sub(r"[,\s]+", " ", p).strip() == re.sub(r"[,\s]+", " ", g).strip() and g != "":
            return True
        if re.fullmatch(r"\([a-z]\)", g):
            m = re.match(r"^\(?([a-z])\)(?:\s|\\|$|\.)", p)
            if m and f"({m.group(1)})" == g:
                return True
            if prompt:
                mo = re.search(rf"^\({re.escape(g[1])}\)\s*(.+)$", prompt, flags=re.M | re.I)
                if mo and p == clean_b(mo.group(1)):
                    return True
        return False
    return False

def call_stream(port, prompt, max_tokens=2560):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_k": 20,
        "top_p": 0.95,
        "repeat_penalty": 1.08,
        "presence_penalty": 0.4,
        "stream": True,
    }
    t0 = time.perf_counter()
    t_first = None
    content = []
    reasoning = []
    prompt_tok = 0
    comp_tok = 0
    finish = ""
    with requests.post(url, json=payload, stream=True, timeout=600) as r:
        r.raise_for_status()
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data: "):
                continue
            body = raw[6:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if "usage" in obj and obj["usage"]:
                prompt_tok = obj["usage"].get("prompt_tokens", prompt_tok)
                comp_tok   = obj["usage"].get("completion_tokens", comp_tok)
            ch = obj.get("choices", [])
            if ch:
                c0 = ch[0]
                if c0.get("finish_reason"):
                    finish = c0["finish_reason"]
                dl = c0.get("delta", {})
                rc = dl.get("reasoning_content")
                tx = dl.get("content")
                if rc or tx:
                    if t_first is None:
                        t_first = time.perf_counter()
                    if rc: reasoning.append(rc)
                    if tx: content.append(tx)
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t_end - t0)
    dec_s = max(t_end - (t_first or t0), 1e-4)
    tps = (max(comp_tok - 1, 0) / dec_s) if t_first else 0.0
    return {
        "content": "".join(content),
        "reasoning_len": len("".join(reasoning)),
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "finish_reason": finish,
        "ttft_s": round(ttft, 3),
        "decode_s": round(dec_s, 3),
        "total_s": round(t_end - t0, 3),
        "decode_tok_s": round(tps, 2),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=150)
    ap.add_argument("--max-tokens", type=int, default=2560)
    ap.add_argument("--max-cache-mib", type=int, default=7500)
    ap.add_argument("--cooldown-s", type=float, default=0.0)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-spawn", action="store_true")
    ap.add_argument("--out", type=str, default=str(OUT_JSONL))
    args = ap.parse_args()

    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))["items"]
    out_path = Path(args.out)
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done[row["idx"]] = row

    todo = [x for x in data[args.start:args.end] if x["idx"] not in done]
    print(f"[runner] range=[{args.start}:{args.end}) total={args.end-args.start} done={args.end-args.start-len(todo)} todo={len(todo)}", flush=True)
    if not todo:
        summarize(out_path, args.start, args.end)
        return

    proc = lf = None
    try:
        if not args.no_spawn:
            proc, lf = start_server(args.port, args.max_cache_mib)
        with open(out_path, "a", encoding="utf-8") as wf:
            for k, item in enumerate(todo, 1):
                if k > 1 and args.cooldown_s > 0:
                    time.sleep(args.cooldown_s)
                res = call_stream(args.port, item["prompt"], args.max_tokens)
                pred = extract_pred(item["task"], res["content"])
                ok = grade(item["task"], pred, item["gold"], item["prompt"])
                rec = {
                    "idx": item["idx"],
                    "task": item["task"],
                    "sub": item["sub"],
                    "src_id": item["src_id"],
                    "gold": item["gold"],
                    "pred": pred,
                    "ok": ok,
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "finish_reason": res["finish_reason"],
                    "reasoning_len": res["reasoning_len"],
                    "ttft_s": res["ttft_s"],
                    "decode_s": res["decode_s"],
                    "total_s": res["total_s"],
                    "decode_tok_s": res["decode_tok_s"],
                    "content_tail": res["content"][-240:],
                }
                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                wf.flush()
                done[item["idx"]] = rec
                sub_rows = [done[x["idx"]] for x in data[args.start:args.end] if x["idx"] in done]
                acc = 100.0 * sum(1 for r in sub_rows if r["ok"]) / len(sub_rows)
                tot_tok = sum(max(r["completion_tokens"] - 1, 0) for r in sub_rows)
                tot_ds  = sum(r["decode_s"] for r in sub_rows)
                avg_tps = tot_tok / max(tot_ds, 1e-4)
                print(f"[{len(sub_rows):3d}/{args.end-args.start}] idx={item['idx']:3d} {item['task']:8s} ok={int(ok)} "
                      f"gen={res['completion_tokens']:4d} tps={res['decode_tok_s']:5.2f} fin={res['finish_reason']:6s} "
                      f"| run_acc={acc:5.1f}% avg_tps={avg_tps:5.2f} pred={pred!r} gold={item['gold']!r}", flush=True)
    finally:
        if proc is not None:
            proc.terminate()
            try: proc.wait(timeout=10)
            except Exception: proc.kill()
        if lf is not None:
            lf.close()

    summarize(out_path, args.start, args.end)

def summarize(out_path: Path, s: int, e: int):
    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if s <= r["idx"] < e]
    if not rows:
        return
    print(f"\n=== SUMMARY [{s}:{e}) N={len(rows)} ===")
    for t in ("mmlu_pro", "math500", "bbh"):
        tr = [r for r in rows if r["task"] == t]
        if not tr: continue
        ok = sum(1 for r in tr if r["ok"])
        trunc = sum(1 for r in tr if r["finish_reason"] == "length")
        tok = sum(max(r["completion_tokens"] - 1, 0) for r in tr)
        ds  = sum(r["decode_s"] for r in tr)
        print(f"  {t:8s}: {ok:3d}/{len(tr):3d} ({100*ok/len(tr):5.1f}%) | trunc={trunc:2d} | tok={tok:6d} | avg_tps={tok/max(ds,1e-4):5.2f}")
    ok = sum(1 for r in rows if r["ok"])
    trunc = sum(1 for r in rows if r["finish_reason"] == "length")
    tok = sum(max(r["completion_tokens"] - 1, 0) for r in rows)
    ds  = sum(r["decode_s"] for r in rows)
    ts  = sum(r["total_s"] for r in rows)
    print(f"  OVERALL : {ok:3d}/{len(rows):3d} ({100*ok/len(rows):5.1f}%) | trunc={trunc:2d} | tok={tok:6d} | avg_tps={tok/max(ds,1e-4):5.2f} | wall={ts/60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
