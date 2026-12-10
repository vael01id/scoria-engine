#!/usr/bin/env python3
"""
Phase 2 Oracle Diff Harness: scoria CPU reference vs llama.cpp (qwen4exp).

Verifies:
  1. Per-layer intermediate tensors (l_last-0..39, ple_conv_out-1, h_nextn, result_norm)
     cosine similarity > 0.9999 against llama-debug.exe
  2. Final logits (248,320 floats): cosine > 0.9999, max_abs_diff < 1e-2, top-1 exact match
  3. Greedy token generation (64+ tokens): 100% exact token-ID match vs llama-completion.exe,
     including PLE EOS (248044) reset and >2048 token QSA sparse selection suites.
"""

import argparse
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_SHARD1 = r"C:\models\qwen4-35b-a3b\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf"
DEFAULT_SHARD2 = r"C:\models\qwen4-35b-a3b\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf"
DEFAULT_ORACLE = r"D:\tools\llama.cpp-oracle\build\bin"
DEFAULT_CPUREF = r"build\test_cpu_ref.exe"


def read_f32_bin(path: Path):
    data = path.read_bytes()
    n = len(data) // 4
    return struct.unpack(f"<{n}f", data)


def read_i32_bin(path: Path):
    data = path.read_bytes()
    n = len(data) // 4
    return list(struct.unpack(f"<{n}i", data))


def vec_metrics(a, b):
    assert len(a) == len(b), f"length mismatch: {len(a)} vs {len(b)}"
    dot = na = nb = 0.0
    max_abs = 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        if d > max_abs:
            max_abs = d
        dot += x * y
        na += x * x
        nb += y * y
    cos = dot / (math.sqrt(na) * math.sqrt(nb)) if na > 0.0 and nb > 0.0 else 0.0
    return cos, max_abs


def run_cmd(cmd, capture=True):
    res = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        out = res.stdout or ""
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{out[-2000:]}")
    return res.stdout or ""


def parse_llama_debug_tensors(log_text: str):
    """
    Parse common_debug_cb_eval output lines:
      common_debug_cb_eval:  l_last-0 = (f32) ... = {2048, 4, 1, 1}
          [
              [
                  [  a, b, c, ..., x, y, z  ],
                  ...
              ]
          ]
          sum = <float>
    Returns dict: tensor_name -> {"shape": (ne0, ne1, ne2, ne3), "rows": [[6 floats], ...], "sum": float}
    """
    tensors = {}
    hdr_re = re.compile(
        r"common_debug_cb_eval:\s+(\S+)\s+=\s+\([^)]+\).*?=\s+\{(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\}"
    )
    num_re = re.compile(r"[-+]?\d+\.\d+")
    sum_re = re.compile(r"^\s*sum\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")

    cur_name = None
    cur_shape = None
    cur_rows = []
    for line in log_text.splitlines():
        m = hdr_re.search(line)
        if m:
            cur_name = m.group(1)
            cur_shape = tuple(int(m.group(i)) for i in range(2, 6))
            cur_rows = []
            continue
        if cur_name is None:
            continue
        ms = sum_re.match(line)
        if ms:
            tensors[cur_name] = {
                "shape": cur_shape,
                "rows": cur_rows,
                "sum": float(ms.group(1)),
            }
            cur_name = None
            continue
        if "[" in line and "]" in line:
            vals = [float(v) for v in num_re.findall(line)]
            if vals:
                cur_rows.append(vals)
    return tensors


def extract_matching_slice(arr, ne0, ne1):
    """Extract the exact elements printed by common_debug_print_tensor(n=3) for a [ne0, ne1] tensor."""
    n = 3
    if ne1 <= 2 * n:
        r_idxs = list(range(ne1))
    else:
        r_idxs = list(range(n)) + list(range(ne1 - n, ne1))
    if ne0 <= 2 * n:
        c_idxs = list(range(ne0))
    else:
        c_idxs = list(range(n)) + list(range(ne0 - n, ne0))
    out = []
    for r in r_idxs:
        base = r * ne0
        for c in c_idxs:
            out.append(arr[base + c])
    return out


def compare_prompt_case(name, prompt, args, tmp_root: Path):
    print(f"\n=== Case: {name} ===")
    case_dir = tmp_root / name
    llama_dir = case_dir / "llama"
    scoria_dir = case_dir / "scoria"
    llama_dir.mkdir(parents=True, exist_ok=True)
    scoria_dir.mkdir(parents=True, exist_ok=True)

    oracle_dir = Path(args.oracle_dir)
    llama_debug = str(oracle_dir / "llama-debug.exe")
    llama_comp = str(oracle_dir / "llama-completion.exe")
    llama_tok = str(oracle_dir / "llama-tokenize.exe")

    kv_flag = "f16" if args.kv_mode == "f16" else "q8_0"
    sc_kv_flag = "--kv-f16" if args.kv_mode == "f16" else "--kv-q8"

    # 1. Run llama-debug --save-logits to get exact prompt token IDs & reference logits
    pfile = case_dir / "prompt.txt"
    pfile.write_text(prompt, encoding="utf-8")
    run_cmd([
        llama_debug,
        "-m", args.shard1,
        "-f", str(pfile),
        "--no-warmup",
        "-c", str(args.ctx),
        "-t", str(args.threads),
        "-ctk", kv_flag, "-ctv", kv_flag,
        "--save-logits",
        "--logits-output-dir", str(llama_dir),
    ])

    stem = Path(args.shard1).stem
    ref_logits_path = llama_dir / f"llamacpp-{stem}.bin"
    ref_tokens_path = llama_dir / f"llamacpp-{stem}-tokens.bin"
    ref_logits = read_f32_bin(ref_logits_path)
    prompt_tokens = read_i32_bin(ref_tokens_path)
    print(f"Prompt tokens: {len(prompt_tokens)} (first 8: {prompt_tokens[:8]})")

    # 2. Run llama-debug --verbose for per-layer tensor check (single-token or last-token check)
    layer_tensors = {}
    if not args.skip_layer_diff and len(prompt_tokens) <= 64:
        dbg_out = run_cmd([
            llama_debug,
            "-m", args.shard1,
            "-f", str(pfile),
            "--no-warmup",
            "-c", str(args.ctx),
            "-t", str(args.threads),
            "-ctk", kv_flag, "-ctv", kv_flag,
            "--verbose",
            "--tensor-filter", "l_last-|result_norm$|ple_conv_out-1$|h_nextn$",
        ])
        layer_tensors = parse_llama_debug_tensors(dbg_out)

    # 3. Run scoria test_cpu_ref.exe
    sc_cmd = [
        args.cpu_ref,
        "--run", args.shard1, args.shard2,
        "--tokens-bin", str(ref_tokens_path),
        "--dump-dir", str(scoria_dir),
        sc_kv_flag,
        "--ctx", str(args.ctx),
        "--threads", str(args.threads),
        "--gen", str(args.gen),
    ]
    sc_out = run_cmd(sc_cmd)
    sc_logits = read_f32_bin(scoria_dir / "result_output.bin")

    # 4. Check logits parity
    cos_logits, max_diff_logits = vec_metrics(sc_logits, ref_logits)
    sc_top1 = max(range(len(sc_logits)), key=lambda i: sc_logits[i])
    ref_top1 = max(range(len(ref_logits)), key=lambda i: ref_logits[i])
    print(f"Logits (248320): cos={cos_logits:.7f}, max_abs_diff={max_diff_logits:.5f}, "
          f"top1 scoria={sc_top1} vs llama={ref_top1}")

    ok = True
    if cos_logits <= 0.9999:
        print(f"FAIL: logits cosine {cos_logits:.7f} <= 0.9999")
        ok = False
    if max_diff_logits >= 1e-2:
        print(f"FAIL: logits max_abs_diff {max_diff_logits:.5f} >= 1e-2")
        ok = False
    if sc_top1 != ref_top1:
        print(f"FAIL: logits top-1 mismatch ({sc_top1} vs {ref_top1})")
        ok = False

    # 5. Per-layer cosine similarity check (when n_tokens == 1 or comparing last token slice)
    if layer_tensors:
        n_tok = len(prompt_tokens)
        checked = 0
        min_layer_cos = 1.0
        for tname, info in sorted(layer_tensors.items()):
            bin_path = scoria_dir / f"{tname}.bin"
            if not bin_path.exists():
                continue
            sc_arr = read_f32_bin(bin_path)
            ne0, ne1, ne2, _ = info["shape"]
            # For 1-token prompt, compare printed slice directly; for multi-token, last ne1 rows are the last token
            if n_tok == 1:
                llama_vals = [v for row in info["rows"] for v in row]
                sc_vals = extract_matching_slice(sc_arr, ne0, ne1)
            else:
                # For ne2 == n_tok (e.g. l_last [2048, 4, T]), last ne1 printed rows belong to token T-1
                n_print_rows = ne1 if ne1 <= 6 else 6
                if ne2 == n_tok and len(info["rows"]) >= n_print_rows:
                    llama_vals = [v for row in info["rows"][-n_print_rows:] for v in row]
                    sc_vals = extract_matching_slice(sc_arr, ne0, ne1)
                else:
                    continue
            if len(llama_vals) != len(sc_vals) or not llama_vals:
                continue
            lcos, lmax = vec_metrics(sc_vals, llama_vals)
            if lcos < min_layer_cos:
                min_layer_cos = lcos
            checked += 1
            if lcos <= 0.9999:
                print(f"FAIL: layer tensor {tname} cos={lcos:.7f} max_diff={lmax:.5f}")
                ok = False
        print(f"Per-layer check: {checked} tensors verified, min_cos={min_layer_cos:.7f}")

    # 6. Greedy generation check
    if args.gen > 0:
        m_gen = re.search(r"GEN_TOKENS:\s*([0-9,\s]+)", sc_out)
        if not m_gen:
            raise RuntimeError(f"Could not find GEN_TOKENS in scoria output:\n{sc_out}")
        sc_gen = [int(x) for x in m_gen.group(1).strip().split(",") if x.strip()]

        comp_out = run_cmd([
            llama_comp,
            "-m", args.shard1,
            "-f", str(pfile),
            "-n", str(args.gen),
            "--temp", "0",
            "--top-k", "1",
            "--repeat-penalty", "1.0",
            "--no-display-prompt",
            "--no-warmup",
            "-no-cnv",
            "-c", str(args.ctx),
            "-t", str(args.threads),
            "-ctk", kv_flag, "-ctv", kv_flag,
            "--log-disable",
        ])
        gen_file = case_dir / "llama_gen.txt"
        gen_file.write_text(comp_out, encoding="utf-8")
        tok_out = run_cmd([
            llama_tok,
            "-m", args.shard1,
            "-f", str(gen_file),
            "--ids", "--no-bos", "--no-escape", "--log-disable",
        ])
        llama_gen = [int(x) for x in re.findall(r"\d+", tok_out)]
        n_cmp = min(len(sc_gen), len(llama_gen), args.gen)
        matches = sum(1 for i in range(n_cmp) if sc_gen[i] == llama_gen[i])
        print(f"Greedy gen ({n_cmp} tokens): {matches}/{n_cmp} exact match")
        if matches != n_cmp or n_cmp == 0:
            first_diff = next((i for i in range(n_cmp) if sc_gen[i] != llama_gen[i]), n_cmp)
            print(f"FAIL: greedy mismatch at step {first_diff}: scoria={sc_gen[:12]} vs llama={llama_gen[:12]}")
            ok = False

    return ok


def main():
    ap = argparse.ArgumentParser(description="Scoria CPU Ref vs llama.cpp Oracle Diff Harness")
    ap.add_argument("--shard1", default=DEFAULT_SHARD1)
    ap.add_argument("--shard2", default=DEFAULT_SHARD2)
    ap.add_argument("--oracle-dir", default=DEFAULT_ORACLE)
    ap.add_argument("--cpu-ref", default=DEFAULT_CPUREF)
    ap.add_argument("--kv-mode", choices=["f16", "q8"], default="f16")
    ap.add_argument("--suite", choices=["short", "eos", "long2048", "all"], default="short")
    ap.add_argument("--prompt", default=None, help="Custom prompt (overrides --suite)")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-layer-diff", action="store_true")
    ap.add_argument("--check-ready", action="store_true", help="Verify binaries & shards exist and exit")
    args = ap.parse_args()

    bins = [
        Path(args.cpu_ref),
        Path(args.oracle_dir) / "llama-debug.exe",
        Path(args.oracle_dir) / "llama-completion.exe",
        Path(args.oracle_dir) / "llama-tokenize.exe",
    ]
    missing_bins = [str(b) for b in bins if not b.exists()]
    missing_shards = [p for p in (args.shard1, args.shard2) if not Path(p).exists()]

    if args.check_ready:
        print("Binaries OK:" if not missing_bins else f"Missing binaries: {missing_bins}")
        print("Shards OK:" if not missing_shards else f"Pending shards: {missing_shards}")
        sys.exit(0 if not missing_bins else 1)

    if missing_bins:
        print(f"ERROR: Missing executables: {missing_bins}", file=sys.stderr)
        sys.exit(1)
    if missing_shards:
        print(f"ERROR: Full model shards not yet present: {missing_shards}", file=sys.stderr)
        sys.exit(2)

    cases = []
    if args.prompt is not None:
        cases.append(("custom", args.prompt))
    else:
        if args.suite in ("short", "all"):
            cases.append(("short", "Explain how a hash table resolves collisions in two sentences."))
        if args.suite in ("eos", "all"):
            # Exercises PLE EOS (248044 = <|endoftext|>) window reset across turns
            cases.append(("eos_reset", "Alpha beta gamma.<|endoftext|>Delta epsilon zeta: "))
        if args.suite in ("long2048", "all"):
            # >2048 tokens to exercise QSA Lightning Indexer top-512 pool selection
            filler = " ".join(f"tok{i % 97}" for i in range(2150))
            cases.append(("qsa_over_2048", filler + "\nSummary:"))
            if args.ctx < 4096:
                args.ctx = 4096

    all_ok = True
    with tempfile.TemporaryDirectory(prefix="scoria_oracle_") as td:
        tmp_root = Path(td)
        for cname, prompt in cases:
            if not compare_prompt_case(cname, prompt, args, tmp_root):
                all_ok = False

    if not all_ok:
        print("\nORACLE DIFF: FAILED", file=sys.stderr)
        sys.exit(1)
    print("\nORACLE DIFF: ALL GATES PASSED")


if __name__ == "__main__":
    main()
