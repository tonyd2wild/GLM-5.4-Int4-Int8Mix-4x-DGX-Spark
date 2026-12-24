import json, random, sys
from vllm import LLM, SamplingParams
def main():
    m = sys.argv[1]; kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    base = dict(skip_tokenizer_init=True, language_model_only=True, attention_backend="FLASHMLA_SPARSE", kv_cache_dtype="fp8_ds_mla",
                block_size=64, max_model_len=16384, max_num_seqs=4, max_num_batched_tokens=2048, kv_cache_memory_bytes=2 * 2**30,
                enforce_eager=True, enable_prefix_caching=False); base.update(kw)
    llm = LLM(m, **base); rng = random.Random(0)
    for n in (20, 60, 100, 200, 500, 1500, 3000, 9000):
        p = [rng.randrange(100, 150000) for _ in range(n)]
        g = lambda ids, k, **s: llm.generate([{"prompt_token_ids": ids}], SamplingParams(temperature=0, max_tokens=k, detokenize=False, ignore_eos=True, **s), use_tqdm=False)[0]
        o = g(p, 24, logprobs=20).outputs[0]; gen = list(o.token_ids)
        dec = [{int(t): l.logprob for t, l in d.items()} for d in o.logprobs]
        pre = g(p + gen, 1, prompt_logprobs=20).prompt_logprobs
        e = [abs(pre[len(p) + i][t].logprob - dec[i][t]) for i, t in enumerate(gen)]
        # A: same position computed as the LAST prefill token (no decode step at all)
        f = [{int(t): l.logprob for t, l in g(p + gen[:i], 1, logprobs=20).outputs[0].logprobs[0].items()} for i in (0, 1, 2, 8)]
        a = [round(abs(f[j].get(gen[i], 99) - dec[i][gen[i]]), 3) for j, i in enumerate((0, 1, 2, 8))]
        b = [round(abs(f[j].get(gen[i], 99) - pre[len(p) + i][gen[i]].logprob), 3) for j, i in enumerate((0, 1, 2, 8))]
        print(f"DIAG n={n} worst={max(e):.3f} per-step={[round(x,2) for x in e]} | last-token-vs-decode(0,1,2,8)={a} last-token-vs-promptlp={b} toklp={[round(dec[i][gen[i]],2) for i in (0,1,2,8)]}", flush=True)
if __name__ == "__main__": main()
