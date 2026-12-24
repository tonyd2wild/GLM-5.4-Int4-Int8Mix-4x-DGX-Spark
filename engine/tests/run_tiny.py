# SPDX-License-Identifier: Apache-2.0
"""Tiny checkpoints on one Spark. Use the 8-expert pair: with 8 experts per token
there is no routing choice, so no expert flips on a near-tie.
  run_tiny.py run /tiny/v2_e8      /out/a.json [mtp tokens]
  run_tiny.py run /tiny/v2_e8_bf16 /out/b.json
  run_tiny.py cmp /out/a.json /out/b.json
`run` compares decode-time logprobs with a second prefill of prompt + output.
Up to 2048 tokens every step must agree within 0.15 (measured rounding floor on
GB10: 0.09 alone, 0.14 with four requests batched). Past that the top-k drops
tokens and random scores have hundreds of near-ties at the cut, so only the
median step is judged here; `probe.py` with "fixed": true is the strict test."""
import json
import random
import sys

LIMIT = 0.15


def run(model, path, mtp=0):
    from vllm import LLM, SamplingParams
    if json.load(open(model + "/config.json"))["text_config"]["n_routed_experts"] != 8:
        sys.exit("use an 8-expert checkpoint: more experts add routing near-ties to the comparison")
    kw = {"speculative_config": {"method": "mtp", "num_speculative_tokens": mtp}} if mtp else {}
    llm = LLM(model, skip_tokenizer_init=True, language_model_only=True, attention_backend="FLASHMLA_SPARSE",
              kv_cache_dtype="fp8_ds_mla", block_size=64, max_model_len=16384, max_num_seqs=4,
              max_num_batched_tokens=2048, kv_cache_memory_bytes=2 * 2**30, enforce_eager=True,
              enable_prefix_caching=False, **kw)
    rng = random.Random(0)
    # below the window, across it, up to the 2048 top-k, past it, several prefill chunks
    prompts = [[rng.randrange(100, 150000) for _ in range(n)] for n in (60, 500, 2000, 3000, 9000)]
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts],
                        SamplingParams(temperature=0, max_tokens=32, logprobs=20, ignore_eos=True, detokenize=False))
    res, bad = [], 0
    for p, o in zip(prompts, outs):
        gen = list(o.outputs[0].token_ids)
        dec = [{int(t): lp.logprob for t, lp in d.items()} for d in o.outputs[0].logprobs]
        again = llm.generate([{"prompt_token_ids": p + gen}],
                             SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=20, detokenize=False))[0]
        err = sorted(abs(again.prompt_logprobs[len(p) + i][t].logprob - dec[i][t]) for i, t in enumerate(gen))
        ok = (err[-1] if len(p) + len(gen) <= 2048 else err[16]) < LIMIT
        bad += not ok
        print("PASS" if ok else "FAIL", f"decode vs prefill, prompt {len(p)}: median {err[16]:.3f} worst {err[-1]:.3f}")
        res.append({"n": len(p), "tokens": gen, "first": dec[0]})
    json.dump(res, open(path, "w"))
    sys.exit(bool(bad))


def cmp(a, b):
    a, b = (json.load(open(x)) for x in (a, b))
    bad = 0
    for x, y in zip(a, b):
        both = x["first"].keys() & y["first"].keys()
        d = max((abs(x["first"][k] - y["first"][k]) for k in both), default=9.0)
        same = sum(p == q for p, q in zip(x["tokens"], y["tokens"]))
        ok = len(both) >= 15 and d < 0.15
        bad += not ok
        print("PASS" if ok else "FAIL", f"prompt {x['n']}: {len(both)}/20 shared top ids, max logprob diff {d:.4f}, {same}/32 equal tokens")
    sys.exit(bool(bad))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    cmp(*sys.argv[2:4])
