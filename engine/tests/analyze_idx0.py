import sys, torch
d = torch.load(sys.argv[1])
for n, x in d.items():
    D, A, B = x["rows"][0]
    s, t = D["scores"][0], A["scores"][0]; e = s - t
    print(f"n={n} decode scores bf16-exact {bool((s.bfloat16().float() == s).all())}, prefill {bool((t.bfloat16().float() == t).all())}; |diff| max {float(e.abs().max()):.2e} mean {float(e.mean()):.2e}; decode == round_bf16(prefill) for {float((t.bfloat16().float() == s).float().mean()):.3f}")
    print("   distinct decode", s.unique().numel(), "of", s.numel(), "| largest |diff| at positions", e.abs().topk(5).indices.tolist(), "| nonzero", int((e != 0).sum()), "| rel err max", float((e.abs() / t.abs().clamp_min(1e-3)).max()))
