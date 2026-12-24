#!/usr/bin/env python3
"""Comprehensive GLM-5.4 prompt-type + c=1..c=16 concurrency + prefill/needle benchmark."""
import argparse, concurrent.futures, json, random, time, urllib.request

URL = "http://127.0.0.1:8010/v1/chat/completions"
MODEL = "glm-5.4"

def stream_chat(prompt, max_tokens=256, temperature=0.0, timeout=600):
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
    text_parts, reason_parts = [], []
    prompt_toks, comp_toks = 0, 0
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
                    if c: text_parts.append(c)
                    if rc: reason_parts.append(rc)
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
                if any(x in k for x in ("drafts_total", "accepted_tokens_total", "accepted_per_draft_pos_total")):
                    out[k] = float(v)
        return out
    except Exception:
        return {}

def diff_spec(b, a):
    drafts, accepted = 0.0, 0.0
    for k, v in a.items():
        d = v - b.get(k, 0.0)
        if "num_drafts_total" in k: drafts = d
        elif "num_accepted_tokens_total" in k: accepted = d
    if drafts <= 0:
        return {"drafts": 0}
    return {"drafts": int(drafts), "tok_per_step": round(1.0 + accepted / drafts, 3)}

PROMPT_TYPES = [
    ("prose", "Write a thorough, clear technical explanation of how multi-node RDMA RoCE all-reduce eliminates NCCL launch latency for small tensor-parallel payloads during LLM decoding.", 512),
    ("coding", "Write a complete, production-ready Python implementation of an async rate-limited HTTP worker pool with exponential backoff, jitter, circuit breaker, and unit tests.", 512),
    ("math_reasoning", "Prove step-by-step why the sum of the first n odd positive integers equals n^2, then solve the recurrence a_n = 3*a_{n-1} - 2*a_{n-2} with a_0=2, a_1=5 and verify a_5.", 512),
    ("json_structured", "Generate a valid JSON array of 12 realistic GPU cluster benchmark records, each with keys: model, precision, tp_size, dcp_size, kv_dtype, context_k, kv_pool_tokens, c1_tok_s, c4_tok_s, prefill_tok_s, notes. Output valid JSON only.", 512),
    ("summary_analysis", "Compare FP8 KV cache, NVFP4 KV cache, and Decode Context Parallelism (DCP) across memory density, attention bandwidth, prefill throughput, and multi-agent concurrency on unified-memory Blackwell systems. Include a structured comparison and tradeoffs.", 512),
]

CONCURRENCY_POOL = [
    "Explain zero-copy RDMA Verbs write-with-immediate and how completion queues track peer arrivals.",
    "Write a Python binary search tree with insert, delete, and in-order traversal methods.",
    "Derive the online softmax rescaling recurrence used in FlashAttention and explain numerical stability.",
    "Output a valid JSON schema describing a distributed job scheduler with priorities, retries, and timeouts.",
    "Explain Mixture-of-Experts routing, load balancing loss, and why batch size changes active expert count.",
    "Write a concise Rust function that parses a CSV line handling quoted fields and escaped quotes.",
    "Explain Multi-Head Latent Attention (MLA) and why compressing KV into a shared latent saves memory.",
    "Compare Ring AllReduce, Tree AllReduce, and 1-shot AllReduce for 12 KiB vs 4 MiB messages.",
    "Write a SQL query using window functions to compute 7-day rolling revenue and rank top products per region.",
    "Explain speculative decoding rejection sampling and why lossless verification preserves exact token distributions.",
    "Describe CUDA graph capture constraints and why dynamic host-device syncs break graph capture.",
    "Write a Python decorator for thread-safe memoization with LRU eviction and cache statistics.",
    "Explain INT4 group-128 weight-only quantization vs FP8/NVFP4 quantization error characteristics.",
    "Summarize best practices for debugging Linux NFSv4 throughput bottlenecks over 200 GbE RoCE.",
    "Solve: a tank fills in 4 hours via pipe A, 6 hours via pipe B, and drains in 12 hours via pipe C. Show exact steps.",
    "Compare unified CPU-GPU memory architectures against discrete PCIe GPUs for large sparse MoE inference.",
]

def make_needle(target_tokens, needle):
    rng = random.Random(target_tokens + 99)
    words = [
        "river", "mountain", "lantern", "harbor", "compass", "quartz", "timber", "meadow",
        "cedar", "marble", "cobalt", "beacon", "voyage", "ledger", "falcon", "orchid",
        "anvil", "bridge", "canyon", "delta", "ember", "forest", "glacier", "horizon",
    ]
    n_words = int(target_tokens * 0.72)
    chunks = [" ".join(rng.choices(words, k=50)) + "." for _ in range(max(10, n_words // 50))]
    chunks.insert(len(chunks) // 2, f"CRITICAL ARCHIVAL CODE: The secret verification token is {needle}. Remember it exactly.")
    return f"Read the following document carefully and find the secret verification token.\n\n" + "\n".join(chunks) + "\n\nWhat is the exact secret verification token? Reply with ONLY the token."

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--concurrencies", default="1,2,4,6,8,12,16")
    ap.add_argument("--conc-tokens", type=int, default=256)
    ap.add_argument("--needles", default="4000,16000,60000,100000,200000,250000")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res = {"tag": args.tag, "prompt_types_c1": {}, "concurrency_sweep": {}, "needles": {}}

    # Warmup
    _ = stream_chat("Say OK.", max_tokens=8, temperature=0.0, timeout=120)

    print("=== 1. Prompt-Type Sweep (c=1, 512 tok, temp=0) ===", flush=True)
    for name, pr, mt in PROMPT_TYPES:
        m0 = get_spec_metrics()
        r = stream_chat(pr, max_tokens=mt, temperature=0.0, timeout=240)
        m1 = get_spec_metrics()
        sp = diff_spec(m0, m1)
        entry = {
            "prompt_toks": r["prompt_toks"], "comp_toks": r["comp_toks"],
            "ttft_s": round(r["ttft_s"], 3), "e2e_s": round(r["e2e_s"], 3),
            "dec_toks_s": round(r["dec_toks_s"], 2), "e2e_toks_s": round(r["e2e_toks_s"], 2),
            "spec": sp,
        }
        res["prompt_types_c1"][name] = entry
        print(f"  [{name:16s}] dec={entry['dec_toks_s']:6.2f} e2e={entry['e2e_toks_s']:6.2f} ttft={entry['ttft_s']:.3f}s toks={entry['comp_toks']} spec={sp}", flush=True)

    print(f"\n=== 2. Concurrency Sweep ({args.concurrencies}, {args.conc_tokens} tok each, temp=0) ===", flush=True)
    for c_str in args.concurrencies.split(","):
        c = int(c_str.strip())
        prompts = [f"[Req {i+1}/c={c}] {CONCURRENCY_POOL[i % len(CONCURRENCY_POOL)]}" for i in range(c)]
        m0 = get_spec_metrics()
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [ex.submit(stream_chat, p, args.conc_tokens, 0.0, 600) for p in prompts]
            rs = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0
        m1 = get_spec_metrics()
        sp = diff_spec(m0, m1)
        tot_tok = sum(r["comp_toks"] for r in rs)
        avg_ttft = sum(r["ttft_s"] for r in rs) / c
        max_ttft = max(r["ttft_s"] for r in rs)
        avg_dec = sum(r["dec_toks_s"] for r in rs) / c
        agg_e2e = tot_tok / max(1e-6, wall_s)
        agg_dec = sum(max(0, r["comp_toks"] - 1) for r in rs) / max(1e-6, wall_s - avg_ttft)
        entry = {
            "c": c, "wall_s": round(wall_s, 3), "total_toks": tot_tok,
            "avg_ttft_s": round(avg_ttft, 3), "max_ttft_s": round(max_ttft, 3),
            "per_user_dec_toks_s": round(avg_dec, 2),
            "agg_dec_toks_s": round(agg_dec, 2),
            "agg_e2e_toks_s": round(agg_e2e, 2),
            "spec": sp,
        }
        res["concurrency_sweep"][f"c{c}"] = entry
        print(f"  [c={c:<2d}] agg_dec={entry['agg_dec_toks_s']:6.2f} agg_e2e={entry['agg_e2e_toks_s']:6.2f} per_user={entry['per_user_dec_toks_s']:5.2f} avg_ttft={entry['avg_ttft_s']:.3f}s max_ttft={entry['max_ttft_s']:.3f}s wall={entry['wall_s']:.2f}s spec={sp}", flush=True)

    print(f"\n=== 3. Prefill & Needle Sweep ({args.needles}) ===", flush=True)
    if args.needles.strip():
        for raw in args.needles.split(","):
            raw = raw.strip()
            if not raw: continue
            tgt = int(raw)
            needle = f"CHAMP-{tgt}-{1000 + (tgt * 11) % 8999}-SPARK"
            r = stream_chat(make_needle(tgt, needle), max_tokens=128, temperature=0.0, timeout=900)
            hit = needle in (r["text"] + " " + r["reasoning"])
            pf_tps = r["prompt_toks"] / max(1e-6, r["ttft_s"])
            entry = {
                "hit": hit, "prompt_toks": r["prompt_toks"],
                "ttft_s": round(r["ttft_s"], 2), "prefill_tps": round(pf_tps, 1),
                "e2e_s": round(r["e2e_s"], 2), "ans": r["text"].strip()[:60],
            }
            res["needles"][str(tgt)] = entry
            print(f"  [NEEDLE {tgt:<6d}] hit={hit} toks={r['prompt_toks']} ttft={entry['ttft_s']}s prefill={entry['prefill_tps']} tok/s ans={entry['ans']!r}", flush=True)

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"SAVED {args.out}", flush=True)

if __name__ == "__main__":
    main()
