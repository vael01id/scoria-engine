---
name: scoria-bench-chart
description: Run Scoria Core/AB benchmarks in safe mode, audit math/BBH/MMLU-Pro grading honestly (including extract_last_boxed escaping), and render/visually verify FT/Economist-style desktop and mobile benchmark charts via headless Chrome. Use when benchmarking or updating charts in docs/.
---

# Scoria Benchmark & Chart

## 1. Safe-Mode Benchmark Invocation
Always keep `Balanced` power plan (`powercfg /getactivescheme`), `--prefix-cache-slots 1`, `--max-cache-mib 6800`, and `cooldown=2s` on long suites.

`run_core300.py` defaults to `--max-cache-mib 7500` and `--cooldown-s 0.0` — override both explicitly:

```powershell
python run_core300.py --start 0 --end 150 --max-tokens 2560 --max-cache-mib 6800 --cooldown-s 2.0 --out bench_core300_results.jsonl
```

- Resumes automatically from existing `idx` entries in `--out`.
- Useful flags: `--port 18089`, `--no-spawn` (attach to running server), `--max-tokens <n>`.
- Model/cache paths hardcoded in `run_core300.py`:
  - `C:\models\qwen4-35b-a3b` (GGUF shards, `experts_soa_even.scpack`, `experts_q3s_even.scpack`, `dflash2_bb_q4k.scdf2`)
  - `D:\scoria_cache` (`experts_soa_odd.scpack`, `experts_q3s_odd.scpack`)
- Keep benchmark logs/runs explicit: record exact CLI flags, commit hash, temperature/sampling args, and server peak RAM.

## 2. Grading & Honest Audit Rules
Follow `run_core300.py`:
- **`extract_last_boxed`**: walk braces from `text.rfind("\\boxed{")` with `depth` counter, skipping escaped braces:
  ```python
  if ch == "\\" and i + 1 < len(text) and text[i + 1] in "{}":
      out.append(text[i : i + 2]); i += 2; continue
  ```
  Return `None` if braces remain unbalanced (`depth != 0`).
- **`norm_math`**: strip `\left`, `\right`, spacing (`\,`, `\;`, `\!`, `\ `), `\$`, `$`, `^\circ`, `°`, `%`, spaces; normalize `\dfrac`/`\tfrac` → `\frac`, `\u2212` → `-`, `\text{...}`/`\mathrm{...}` → inner text, `\fracab` → `\frac{a}{b}`, trailing `.`.
- **`math500` numeric equivalence**: `abs(pred - gold) <= 1e-6 * max(1.0, abs(gold))` with `math.isfinite` guard (also check RHS after `=` and unit-stripped form).
- **`bbh`**: strip formatting macros, lowercase, collapse whitespace, match `(a)` option letter or exact option text from prompt; map `plausible`/`implausible` to `yes`/`no`.
- **Honest audit:** Always report `finish_reason == "length"` truncation count separately. Never silently overwrite failed items with retries — if a retry bar/marker is plotted (e.g. MATH-500 `@4096`), label original vs retry transparently. Audit raw `content_tail` on disagreements before changing grading regexes.

## 3. FT / Economist Chart Render & Visual Check
Output targets in `docs/`:
- Desktop landscape: `docs/benchmark_core_v2.png`
- Mobile vertical: `docs/benchmark_core_v2_mobile.png`

Style rules:
- Crisp editorial hierarchy (FT/Economist palette: warm neutral canvas, restrained accent bars, subtle horizontal rules, bold short headline + subtitle with scope/N/mode/lossless note).
- Keep Decode summary compact (few high-signal bars, direct value labels, no redundant dashed clutter).
- Keep exact numeric values synced with JSONL summary.

Render via headless Chrome (Edge fallback):
```powershell
$chrome = "C:\Program Files\Google\Chrome\Application\chrome.exe"
if (-not (Test-Path $chrome)) { $chrome = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" }
& $chrome --headless=new --disable-gpu --screenshot="docs\benchmark_core_v2.png" --window-size=1200,720 "file:///path/to/chart_desktop.html"
& $chrome --headless=new --disable-gpu --screenshot="docs\benchmark_core_v2_mobile.png" --window-size=640,1080 "file:///path/to/chart_mobile.html"
```

**Mandatory Visual Gate:** Open every generated PNG with `read_file` to verify:
- Zero text clipping, label overlap, or off-canvas bars.
- Legible font sizes on both desktop and mobile viewports.
- Numbers, units, lossless/opt-in badges match the logged JSONL totals.
