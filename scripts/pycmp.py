import torch

a = torch.load("/tmp/ref_l0_packed.pt")
b = torch.load("/tmp/ref_l0_unpacked.pt")
Ka, Va = a["K"], a["V"]
Kb, Vb = b["K"], b["V"]
kd = (Ka - Kb).abs()
vd = (Va - Vb).abs()
print("SHAPES:", tuple(Ka.shape), tuple(Kb.shape), flush=True)
print("K_MAXDIFF:", f"{kd.max().item():.6f}", flush=True)
print("V_MAXDIFF:", f"{vd.max().item():.6f}", flush=True)
print("K_NE0:", f"{(kd > 0).sum().item()}", "of", kd.numel(), flush=True)
print("V_NE0:", f"{(vd > 0).sum().item()}", "of", vd.numel(), flush=True)
print("K_EQUAL:", bool(torch.equal(Ka, Kb)), "V_EQUAL:", bool(torch.equal(Va, Vb)),
      flush=True)
if kd.max().item() > 0:
    idx = torch.nonzero(kd == kd.max()).tolist()[:5]
    for i in idx:
        t, h, d = i
        print("K_WORST:", i, "packed:", f"{Ka[t, h, d].item():.6f}",
              "unpacked:", f"{Kb[t, h, d].item():.6f}", flush=True)
