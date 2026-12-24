#!/usr/bin/env python3
"""Standardized GLM-5.4 benchmark & verification suite for overnight campaign."""
import argparse, concurrent.futures, json, random, time, urllib.request

URL = "http://127.0.0.1:8010/v1/chat/completions"
MODEL = "glm-5.4"

def stream_chat(prompt, max_tokens=256, temperature=0.0, timeout=300):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    last_t = t0
    text_parts = []
    reason_parts = []
    prompt_toks = 0
    comp_toks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                prompt_toks = obj["usage"].get("prompt_tokens", prompt_toks)
                comp_toks = obj["usage"].get("completion_tokens", comp_toks)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning") or delta.get("reasoning_content") or ""
                if c or rc:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    last_t = now
                    if c:
                        text_parts.append(c)
                    if rc:
                        reason_parts.append(rc)
    e2e_s = time.perf_counter() - t0
    dec_s = max(1e-6, last_t - (t0 + (ttft or 0.0)))
    return {
        "prompt_toks": prompt_toks,
        "comp_toks": comp_toks,
        "ttft_s": ttft or e2e_s,
        "e2e_s": e2e_s,
        "dec_toks_s": (max(0, comp_toks - 1) / dec_s) if comp_toks > 1 else 0.0,
        "e2e_toks_s": comp_toks / max(1e-6, e2e_s),
        "text": "".join(text_parts),
        "reasoning": "".join(reason_parts),
    }

def get_spec_metrics():
    try:
        txt = urllib.request.urlopen("http://127.0.0.1:8010/metrics", timeout=10).read().decode()
        out = {}
        for line in txt.splitlines():
            if line.startswith("vllm:spec_decode_num_"):
                k, v = line.split(" ", 1)
                if "drafts_total" in k or "accepted_tokens_total" in k or "draft_tokens_total" in k or "accepted_per_draft_pos_total" in k:
                    out[k] = float(v)
        return out
    except Exception:
        return {}

def diff_spec(before, after):
    drafts = 0.0
    accepted = 0.0
    per_pos = {}
    for k, v in after.items():
        d = v - before.get(k, 0.0)
        if "num_drafts_total" in k:
            drafts = d
        elif "num_accepted_tokens_total" in k:
            accepted = d
        elif "accepted_per_draft_pos_total" in k and 'position="' in k:
            pos = int(k.split('position="')[1].split('"')[0])
            per_pos[pos] = d
    if drafts <= 0:
        return {"drafts": 0}
    return {
        "drafts": int(drafts),
        "tok_per_step": round(1.0 + accepted / drafts, 3),
        "pos_acc": {p: round(per_pos[p] / drafts, 3) for p in sorted(per_pos)},
    }

def make_needle_prompt(target_tokens, needle):
    rng = random.Random(target_tokens)
    words = [
        "river", "mountain", "lantern", "harbor", "compass", "quartz", "timber", "meadow",
        "cedar", "marble", "cobalt", "beacon", "voyage", "ledger", "falcon", "orchid",
        "anvil", "bridge", "canyon", "delta", "ember", "forest", "glacier", "horizon",
    ]
    # ~1.3 tokens/word on average
    n_words = int(target_tokens * 0.72)
    chunks = [" ".join(rng.choices(words, k=50)) + "." for _ in range(max(10, n_words // 50))]
    pos = len(chunks) // 2
    chunks.insert(pos, f"CRITICAL ARCHIVAL CODE: The secret verification token is {needle}. Remember it exactly.")
    hay = "\n".join(chunks)
    return f"Read the following document carefully and find the secret verification token.\n\n{hay}\n\nWhat is the exact secret verification token? Reply with ONLY the token."

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--needles", default="16000,60000")
    ap.add_argument("--skip-sanity", action="store_true")
    ap.add_argument("--skip-c4", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    res = {"tag": args.tag}

    # Warmup
    _ = stream_chat("Say OK.", max_tokens=8, temperature=0.0, timeout=120)

    # 1. Sanity (10 short factual/coding checks)
    if not args.skip_sanity:
        checks = [
            ("math_17x23", "Compute 17 * 23. Give only the integer.", lambda t: "391" in t),
            ("capital_jp", "What is the capital of Japan? One word.", lambda t: "tokyo" in t.lower()),
            ("chem_water", "What is the chemical formula and molar mass of water? Be brief.", lambda t: ("h2o" in t.lower() or "h₂o" in t.lower()) and "18" in t),
            ("json_out", 'Return strictly JSON: {"a": 1, "b": 2}', lambda t: '"a"' in t and '"b"' in t),
            ("sort_nums", "Sort ascending: 9, 2, 7, 1, 5. Output comma-separated numbers only.", lambda t: "1, 2, 5, 7, 9" in t or "1,2,5,7,9" in t),
            ("py_rev", "Write a one-line Python lambda that reverses a string s.", lambda t: "[::-1]" in t),
            ("logic", "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Yes or No.", lambda t: "yes" in t.lower()),
            ("primes", "List the first 5 prime numbers separated by commas.", lambda t: "2" in t and "3" in t and "5" in t and "7" in t and "11" in t),
            ("planet", "Which planet is known as the Red Planet? One word.", lambda t: "mars" in t.lower()),
            ("hex", "What is decimal 255 in hexadecimal? Give only the hex digits.", lambda t: "ff" in t.lower()),
        ]
        passed = 0
        details = {}
        for name, prompt, fn in checks:
            r = stream_chat(prompt, max_tokens=256, temperature=0.0, timeout=120)
            ok = fn(r["text"])
            if ok:
                passed += 1
            details[name] = {"ok": ok, "ans": r["text"].strip()[:60]}
        res["sanity"] = {"passed": passed, "total": len(checks), "details": details}
        print(f"[SANITY] {passed}/{len(checks)}", flush=True)

    # 2. c=1 speed (prose 256, prose 512, code 512)
    prompts_c1 = [
        ("c1_prose_256", "Write a clear, detailed technical explanation of how distributed GPU inference pipelines overlap communication and computation using CUDA graphs and RDMA.", 256),
        ("c1_prose_512", "Explain the complete physics of memory-bandwidth-bound LLM autoregressive decoding, speculative decoding acceptance math, and KV cache quantization tradeoffs in detail.", 512),
        ("c1_code_512", "Write a clean, well-documented Python implementation of a thread-safe LRU cache with TTL expiration using collections.OrderedDict and unit tests.", 512),
    ]
    res["c1"] = {}
    for name, pr, mt in prompts_c1:
        m0 = get_spec_metrics()
        r = stream_chat(pr, max_tokens=mt, temperature=0.0, timeout=240)
        m1 = get_spec_metrics()
        sp = diff_spec(m0, m1)
        res["c1"][name] = {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k not in ("text", "reasoning")}
        res["c1"][name]["spec"] = sp
        print(f"[{name}] dec={r['dec_toks_s']:.2f} e2e={r['e2e_toks_s']:.2f} ttft={r['ttft_s']:.3f}s toks={r['comp_toks']} spec={sp}", flush=True)

    # 3. c=4 concurrent 256 tok
    if not args.skip_c4:
        c4_prompts = [
            f"Explain concept #{i}: {topic} in clear technical prose."
            for i, topic in enumerate([
                "zero-copy RDMA Verbs write-with-immediate",
                "flash attention online softmax rescaling",
                "mixture-of-experts load balancing loss",
                "multi-head latent attention KV compression",
            ], 1)
        ]
        m0 = get_spec_metrics()
        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(stream_chat, p, 256, 0.0, 240) for p in c4_prompts]
            c4_rs = [f.result() for f in futs]
        wall_s = time.perf_counter() - t_start
        m1 = get_spec_metrics()
        tot_tok = sum(r["comp_toks"] for r in c4_rs)
        avg_ttft = sum(r["ttft_s"] for r in c4_rs) / 4.0
        avg_dec = sum(r["dec_toks_s"] for r in c4_rs) / 4.0
        agg_e2e = tot_tok / max(1e-6, wall_s)
        agg_dec = sum(max(0, r["comp_toks"] - 1) for r in c4_rs) / max(1e-6, wall_s - avg_ttft)
        sp = diff_spec(m0, m1)
        res["c4"] = {
            "wall_s": round(wall_s, 3), "total_toks": tot_tok,
            "avg_ttft_s": round(avg_ttft, 3), "avg_per_req_dec": round(avg_dec, 2),
            "agg_dec_toks_s": round(agg_dec, 2), "agg_e2e_toks_s": round(agg_e2e, 2),
            "spec": sp,
        }
        print(f"[c4] agg_dec={agg_dec:.2f} agg_e2e={agg_e2e:.2f} per_req={avg_dec:.2f} ttft={avg_ttft:.3f}s wall={wall_s:.2f}s spec={sp}", flush=True)

    # 4. Needles + Cold Prefill speed
    res["needles"] = {}
    if args.needles.strip():
        for raw in args.needles.split(","):
            raw = raw.strip()
            if not raw:
                continue
            tgt = int(raw)
            needle = f"SPARK-{tgt}-{1000 + (tgt * 7) % 8999}-OMEGA"
            prompt = make_needle_prompt(tgt, needle)
            r = stream_chat(prompt, max_tokens=128, temperature=0.0, timeout=900)
            hit = needle in (r["text"] + " " + r["reasoning"])
            prefill_tps = r["prompt_toks"] / max(1e-6, r["ttft_s"])
            res["needles"][str(tgt)] = {
                "hit": hit, "prompt_toks": r["prompt_toks"],
                "ttft_s": round(r["ttft_s"], 2), "prefill_tps": round(prefill_tps, 1),
                "e2e_s": round(r["e2e_s"], 2), "ans": r["text"].strip()[:60],
            }
            print(f"[NEEDLE {tgt}] hit={hit} prompt_toks={r['prompt_toks']} ttft={r['ttft_s']:.2f}s prefill={prefill_tps:.1f} tok/s ans={r['text'].strip()[:40]!r}", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    print("SUMMARY_JSON:", json.dumps({k: v for k, v in res.items() if k != "sanity"}), flush=True)

if __name__ == "__main__":
    main()
