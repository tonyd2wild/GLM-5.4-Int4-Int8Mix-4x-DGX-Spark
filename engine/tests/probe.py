# SPDX-License-Identifier: Apache-2.0
r"""Where do two routes to the same token first differ? In-process, test only.
  probe.py MODEL OUT.pt [json: n, steps, topk, engine={...}]
"fixed": true replaces every selection past K tokens by evenly spaced ones.
Routes: one cached decode step; the same position as last prefill token, twice.
Records per layer: hidden state, indexer scores and selected set of that row."""
import json, os, random, sys
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
import vllm.model_executor.layers.indexer_topk as TK
import vllm.models.glm_loop.common.layout as LAY

opt = {"n": [2500, 4000], "steps": 24, "topk": 2048, "engine": {}, **(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})}
kw = {}
if opt["topk"] != 2048:
    LAY.GLM_LOOP_REQUIRED_INDEX_TOPK = opt["topk"]
    kw["hf_overrides"] = {"text_config": {"index_topk": opt["topk"]}}
REC = None


def wrap(name):
    orig = getattr(TK.SparseIndexerTopk, name)
    def f(self, logits, *args):
        orig(self, logits, *args)
        if opt.get("fixed"):  # same evenly spaced tokens on every route: no selection left to differ
            out = args[2]; K = out.shape[1]; rows = out.shape[0]
            end = (args[1] if args[0] is None else args[1] - args[0]) if name == "forward_prefill" else args[0].reshape(-1)[:rows]
            idx = (torch.arange(K, device=out.device)[None] * end[:, None].long() // K).int()
            out.copy_(torch.where(end[:, None] > K, idx, out))
        if REC is None: return
        if name == "forward_prefill": idx, end = args[2][-1], int(args[1][-1]) - (0 if args[0] is None else int(args[0][-1]))
        else: idx, end = args[2][logits.shape[0] - 1], int(args[0].reshape(-1)[-1])
        REC["scores"].append(logits[-1, :end].float().cpu().clone()); REC["idx"].append(idx.cpu().clone()); REC["dtype"] = str(logits.dtype)
    setattr(TK.SparseIndexerTopk, name, f)
    if name == "forward": TK.SparseIndexerTopk.__call__ = torch.nn.Module.__call__


wrap("forward_prefill"); wrap("forward")
from vllm import LLM, SamplingParams
llm = LLM(sys.argv[1], skip_tokenizer_init=True, language_model_only=True, attention_backend="FLASHMLA_SPARSE", kv_cache_dtype="fp8_ds_mla",
          **{**dict(block_size=64, max_model_len=16384, max_num_seqs=4, max_num_batched_tokens=2048, kv_cache_memory_bytes=2 * 2**30,
          enforce_eager=True, enable_prefix_caching=False), **opt["engine"]}, **kw)


def hook_all(model):
    import re
    names = [n for n, _ in model.named_modules() if re.search(r"layers\.\d+(\.(self_attn|mlp))?$", n)]
    for n, m in model.named_modules():
        if n in names:
            def h(mod, a, out, n=n):
                if REC is None: return
                o = out[0] if isinstance(out, (tuple, list)) else out
                REC["h"].setdefault(n, []).append(o[-1].float().cpu().clone())
            m.register_forward_hook(h)
    return names[:6], len(names)


print("HOOKS", llm.apply_model(hook_all))


def gen(ids, k):
    return llm.generate([{"prompt_token_ids": ids}], SamplingParams(temperature=0, max_tokens=k, detokenize=False, ignore_eos=True, logprobs=20), use_tqdm=False)[0].outputs[0]


def last(ids):  # records of the final chunk only
    global REC
    REC = {"scores": [], "idx": [], "h": {}}
    o = gen(ids, 1); r = REC; REC = None
    L = len(ids)
    keep = [i for i, s in enumerate(r["scores"]) if s.numel() == L]
    return {"scores": [r["scores"][i] for i in keep], "idx": [r["idx"][i] for i in keep], "h": {k: v[-1] for k, v in r["h"].items()},
            "dtype": r.get("dtype"), "lp": {int(t): l.logprob for t, l in o.logprobs[0].items()}}


out, rng, worst = {}, random.Random(0), 0.0
for n in opt["n"]:
    p = [rng.randrange(100, 150000) for _ in range(n)]
    REC = {"scores": [], "idx": [], "h": {}}
    o = gen(p, opt["steps"]); r = REC; REC = None
    g = list(o.token_ids); per = {k: v[-(opt["steps"] - 1):] for k, v in r["h"].items()}
    rows = []
    for i in range(1, opt["steps"]):
        ids = p + g[:i]; A, B = last(ids), last(ids)
        keep = [j for j, s in enumerate(r["scores"]) if s.numel() == len(ids)]
        D = {"scores": [r["scores"][j] for j in keep], "idx": [r["idx"][j] for j in keep], "h": {k: v[i - 1] for k, v in per.items()},
             "lp": {int(t): l.logprob for t, l in o.logprobs[i].items()}}
        rows.append((D, A, B))
        def lpd(x, y): c = x["lp"].keys() & y["lp"].keys(); return max((abs(x["lp"][t] - y["lp"][t]) for t in c), default=99), len(c)
        def sw(x, y): return [len(set(u.tolist()) - set(v.tolist())) for u, v in zip(x["idx"], y["idx"])]
        def chosen(x, y): t = g[i]; return abs(x["lp"].get(t, 99) - y["lp"].get(t, 99))
        def hd(x, y): return " ".join(f"{k.split('layers.')[-1]}:{float((x['h'][k]-y['h'][k]).norm()/y['h'][k].norm()):.3f}" for k in y["h"])
        d, c = lpd(D, A); worst = max(worst, chosen(D, A))
        print(f"PROBE n={n} i={i} chosen {chosen(D, A):.3f} dec-vs-pre {d:.3f} ({c}/20) swaps {sw(D, A)} | pre-vs-pre {lpd(A, B)[0]:.3f} swaps {sw(A, B)}", flush=True)
        if d > 0.2 or c < 15 or i == 1: print("   rel hidden diff", hd(D, A), flush=True)
    out[n] = {"prompt": p, "gen": g, "rows": rows}
torch.save(out, sys.argv[2])
if opt.get("fixed"):
    print("PASS" if worst < 0.15 else "FAIL", f"fixed selection, worst chosen-token difference {worst:.3f}", flush=True)
    sys.exit(worst >= 0.15)
