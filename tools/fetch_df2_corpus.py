#!/usr/bin/env python3
"""Fetch a balanced ID/EN/code/math replay corpus for DFlash2 tap dumping."""
import json
import os
import random
import sys
import urllib.parse
import urllib.request

DELIM = "\n<|SCORIA_DOC|>\n"


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    q = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    url = f"https://datasets-server.huggingface.co/rows?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "scoria-df2-corpus/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    return [x["row"] for x in data.get("rows", [])]


def fmt_turn(user: str, assistant: str, think_off: bool = True) -> str:
    prefix = "<think></think>" if think_off else "<think>"
    return (
        f"<|im_start|>user\n{user.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{prefix}{assistant.strip()}<|im_end|>"
    )


def gather_docs(target_chars: int = 850_000, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    docs_id, docs_en, docs_code, docs_math = [], [], [], []

    # 1. Indonesian chat (40%)
    need_id = int(target_chars * 0.40)
    cur = 0
    for off in range(0, 1200, 100):
        if cur >= need_id:
            break
        rows = fetch_rows("FreedomIntelligence/alpaca-gpt4-indonesian", "default", "train", off, 100)
        for r in rows:
            conv = r.get("conversations") or []
            if len(conv) >= 2:
                parts = []
                for m in conv[:6]:
                    fr = m.get("from", "")
                    val = (m.get("value") or "").strip()
                    if not val:
                        continue
                    if fr == "human":
                        parts.append(f"<|im_start|>user\n{val}<|im_end|>")
                    elif fr == "gpt":
                        parts.append(f"<|im_start|>assistant\n<think></think>{val}<|im_end|>")
                if len(parts) < 2:
                    continue
                txt = "\n".join(parts)
            else:
                ins = (r.get("instruction") or "").strip()
                inp = (r.get("input") or "").strip()
                out = (r.get("output") or "").strip()
                if not ins or not out:
                    continue
                u = f"{ins}\n\n{inp}" if inp else ins
                txt = fmt_turn(u, out, think_off=True)
            docs_id.append(txt)
            cur += len(txt)
            if cur >= need_id:
                break

    # 2. English multi-turn chat (25%)
    need_en = int(target_chars * 0.25)
    cur = 0
    for off in range(0, 600, 100):
        if cur >= need_en:
            break
        rows = fetch_rows("HuggingFaceH4/ultrachat_200k", "default", "train_sft", off, 100)
        for r in rows:
            msgs = r.get("messages") or []
            if len(msgs) < 2:
                continue
            parts = []
            for m in msgs[:6]:
                role = m.get("role", "")
                cnt = (m.get("content") or "").strip()
                if role in ("user", "assistant") and cnt:
                    if role == "assistant":
                        parts.append(f"<|im_start|>assistant\n<think></think>{cnt}<|im_end|>")
                    else:
                        parts.append(f"<|im_start|>user\n{cnt}<|im_end|>")
            if len(parts) >= 2:
                txt = "\n".join(parts)
                if len(txt) > 3600:
                    txt = txt[:3600]
                docs_en.append(txt)
                cur += len(txt)
                if cur >= need_en:
                    break

    # 3. Code (20%)
    need_code = int(target_chars * 0.20)
    cur = 0
    for off in range(0, 800, 100):
        if cur >= need_code:
            break
        rows = fetch_rows("iamtarun/python_code_instructions_18k_alpaca", "default", "train", off, 100)
        for r in rows:
            ins = (r.get("instruction") or "").strip()
            inp = (r.get("input") or "").strip()
            out = (r.get("output") or "").strip()
            if not ins or not out:
                continue
            u = f"{ins}\n\n{inp}" if inp else ins
            txt = fmt_turn(u, out, think_off=True)
            docs_code.append(txt)
            cur += len(txt)
            if cur >= need_code:
                break

    # 4. Math / reasoning (15%)
    need_math = int(target_chars * 0.15)
    cur = 0
    for off in range(0, 600, 100):
        if cur >= need_math:
            break
        rows = fetch_rows("meta-math/MetaMathQA", "default", "train", off, 100)
        for r in rows:
            q = (r.get("query") or "").strip()
            a = (r.get("response") or "").strip()
            if not q or not a:
                continue
            txt = fmt_turn(q, a, think_off=True)
            docs_math.append(txt)
            cur += len(txt)
            if cur >= need_math:
                break

    all_docs = docs_id + docs_en + docs_code + docs_math
    rng.shuffle(all_docs)
    print(
        f"Fetched docs: ID={len(docs_id)} ({sum(map(len, docs_id))} ch), "
        f"EN={len(docs_en)} ({sum(map(len, docs_en))} ch), "
        f"CODE={len(docs_code)} ({sum(map(len, docs_code))} ch), "
        f"MATH={len(docs_math)} ({sum(map(len, docs_math))} ch), total={len(all_docs)}"
    )
    return all_docs


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else r"D:\scoria_cache\df2_corpus_mix.txt"
    target_chars = int(sys.argv[2]) if len(sys.argv) > 2 else 850_000
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    docs = gather_docs(target_chars=target_chars)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(DELIM.join(docs) + "\n")
    print(f"Wrote {out} ({os.path.getsize(out) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
