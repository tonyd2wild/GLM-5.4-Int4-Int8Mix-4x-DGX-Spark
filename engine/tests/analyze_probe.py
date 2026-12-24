import sys, torch
d = torch.load(sys.argv[1])
for n, x in d.items():
    print(f"== n={n} score dtype {x['rows'][0][1]['dtype']}  gen {x['gen']}")
    for i, (D, A, B) in enumerate(x["rows"], 1):
        if i not in (1, 2, 6, 9, 15, 16, 17, 20): continue
        rel = lambda u, v, k: float((u["h"][k] - v["h"][k]).norm() / v["h"][k].norm())
        ks = [k for k in A["h"] if k.count(".") >= 3]
        print(f"i={i} pre-vs-pre hidden:", " ".join(f"{k.split('layers.')[-1]}:{rel(A,B,k):.4f}" for k in ks))
        if i in (2, 17): print("   norms", " ".join(f"{k.split('layers.')[-1]}:{float(A['h'][k].norm()):.3g}" for k in ks))
        for tag, P, Q in (("dec/pre", D, A), ("pre/pre", A, B)):
            for l, (s, t, a, b) in enumerate(zip(P["scores"], Q["scores"], P["idx"], Q["idx"])):
                a, b = set(a.tolist()) - {-1}, set(b.tolist()) - {-1}
                for sc, ix in ((s, a), (t, b)):
                    want = sc.topk(2048).values.min(); assert len(ix) == 2048 and float(sc[list(ix)].min()) >= float(want), "NOT A VALID TOP-K"
                th = float(t.topk(2048).values[-1]); noise = float((s - t).abs().max()); sd = float(t.std())
                sw = list(a ^ b); gap = max((abs(float(t[j]) - th) for j in sw), default=0)
                near = int(((t - th).abs() <= noise).sum())
                print(f"   {tag} idx{l}: score noise max {noise:.2e} (sd {sd:.2e}) threshold {th:.3e} swapped {len(sw)//2} worst swapped margin {gap:.2e} tokens within noise {near} distinct {t.unique().numel()}/{t.numel()}")
