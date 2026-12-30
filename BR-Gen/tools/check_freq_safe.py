"""Checks for NFA_ViT_Freq + train_freq.py (CPU is enough, about 1 min; uses the GPU if present).

    python tools/check_freq_safe.py

Random stand-in weights, small images. "old" is NFA_ViT(fusion=concat) under fp16 autocast.
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_zoo.nfa_vit.nfa_vit import NFA_ViT                                          # noqa: E402
from model_zoo.nfa_vit.nfa_vit_freq import NFA_ViT_Freq                                # noqa: E402
from model_zoo.nfa_vit.DnCNN import DnCNN                                              # noqa: E402
from model_zoo.nfa_vit.noisebackbone_segformer_b0 import MixVisionTransformer_b0       # noqa: E402
from model_zoo.nfa_vit.imagebackbone_segformer_b2 import MixVisionTransformer_b2       # noqa: E402
from train_freq import CheckedStep, MAX_CONSECUTIVE_SKIPS                              # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FAIL = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAIL.append(name)


tmp = tempfile.mkdtemp()
torch.manual_seed(123)
W = [os.path.join(tmp, n) for n in ("np.pth", "b0.pth", "b2.pth")]
torch.save(DnCNN(nplanes_in=3, nplanes_out=1, features=64, kernel=3, depth=17, activation="relu",
                 lastact="linear", residual=True, bn=True).layers.state_dict(), W[0])
torch.save(MixVisionTransformer_b0(in_chans=3).state_dict(), W[1])
torch.save(MixVisionTransformer_b2(in_chans=3).state_dict(), W[2])
torch.manual_seed(0)
X = torch.randn(2, 3, 64, 64, device=DEV)
M = (torch.rand(2, 1, 64, 64, device=DEV) > 0.7).float()
L = torch.tensor([1, 0], device=DEV)


def build(cls, **kw):
    torch.manual_seed(42)
    return cls(*W, **kw).to(DEV)


def run(model, amp, train=True):
    model.train(train)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(7)
    with torch.autocast(DEV, dtype=torch.float16, enabled=amp):     # what IMDLBenCo's trainer does
        out = model(X, M, L)
    out["backward_loss"].backward()
    return out


def bad_grads(model):
    return sum(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters())


def all_finite(model):
    return all(bool(torch.isfinite(v).all()) for v in model.state_dict().values())


# ---- 1. same model as the documented design ----------------------------------------------------
old = build(NFA_ViT, use_freq_branch="true", fusion="concat")
new = build(NFA_ViT_Freq)
so, sn = old.state_dict(), new.state_dict()
check("1a same parameters and initialisation as NFA_ViT concat",
      so.keys() == sn.keys() and all(torch.equal(so[k], sn[k]) for k in so), f"{len(sn)} tensors")
for m in (old, new):                          # non-zero fusion, so the frequency path is exercised
    torch.manual_seed(1)
    for p in m.freq_fusion.proj:
        torch.nn.init.normal_(p.weight, std=1e-3)
oo, on = run(old, amp=False), run(new, amp=False)
check("1b float32: same loss and outputs", all(torch.allclose(oo[k], on[k], rtol=1e-5, atol=1e-6)
      for k in ("backward_loss", "pred_mask", "pred_label")), f"loss {on['backward_loss'].item():.6f}")
go, gn = ({n: p.grad for n, p in m.named_parameters()} for m in (old, new))
check("1c float32: same gradients", all((go[n] is None) == (gn[n] is None) and
      (go[n] is None or torch.allclose(go[n], gn[n], rtol=1e-3, atol=1e-6)) for n in go),
      f"{sum(g is not None for g in gn.values())} tensors")

# ---- 2. autocast --------------------------------------------------------------------------------
# Eval mode (no drop-path): its random draws depend on the dtype, so train-mode losses differ anyway.
oa, of = run(new, amp=True, train=False), run(new, amp=False, train=False)
check("2a autocast: loss close to float32",
      abs(oa["backward_loss"].item() - of["backward_loss"].item()) < 5e-3,
      f"{oa['backward_loss'].item():.6f} vs {of['backward_loss'].item():.6f}")
oa = run(new, amp=True)
got = {n for n, p in new.named_parameters() if p.grad is not None}
check("2b autocast, train mode: gradients finite and on the same tensors as the old model",
      bad_grads(new) == 0 and got == {n for n, g in go.items() if g is not None}
      and not any(n.startswith("noise_") for n in got),
      f"{sum(n.startswith('freq_') for n in got)} of them in the frequency branch")
check("2c outputs are float32", all(oa[k].dtype == torch.float32 for k in ("pred_mask", "pred_label", "backward_loss")))
seen = {}
hooks = [m.noise_backbone.register_forward_hook(lambda mod, i, o, t=t: seen.update({t: o[1]}))
         for t, m in (("old", old), ("new", new))]
run(old, amp=True), run(new, amp=True)
for h in hooks:
    h.remove()
check("2d autocast: noise masks identical to the old model's",
      all(torch.equal(a, b) for a, b in zip(seen["old"], seen["new"])))
for ft in ("dct", "haar"):
    v = build(NFA_ViT_Freq, freq_type=ft)
    run(v, amp=True)
    check(f"2e {ft}: forward and backward finite", bad_grads(v) == 0)

# ---- 3. large activations: the case that breaks fp16 ---------------------------------------------
for where in ("freq_backbone", "image_backbone"):
    res = {}
    for tag, m in (("old", old), ("new", new)):
        bias = getattr(m, where).block2[0].mlp.dwconv.dwconv.bias
        keep = bias.detach().clone()
        with torch.no_grad():
            bias[0] += 300.0                     # one channel at ~300 entering GELU; limit is 65,504
        o = run(m, amp=True)
        res[tag] = (bool(torch.isfinite(o["backward_loss"])), bad_grads(m))
        with torch.no_grad():
            bias.copy_(keep)
    check(f"3a {where}: activation of 300 before GELU, new model finite", res["new"] == (True, 0))
    check(f"3b {where}: the same activation breaks the old fp16 model although its loss is finite",
          res["old"][0] and res["old"][1] > 0, f"{res['old'][1]} gradient tensors non-finite")

# ---- 4. optimizer step ----------------------------------------------------------------------------
p = torch.nn.Parameter(torch.ones(3, device=DEV))
opt = torch.optim.AdamW([p], lr=1e-3)
sc = torch.amp.GradScaler(DEV)
sc.scale(torch.ones(1, device=DEV))
sc._scale.fill_(0.0)                                    # the value found in checkpoint-25 of job 2055
sc.scale(p.sum()).backward()
sc.step(opt)
check("4a GradScaler at scale 0 writes NaN into the weights (the gap)", bool(torch.isnan(p).all()))

opt = torch.optim.AdamW([q for q in new.parameters() if q.requires_grad], lr=2e-4, weight_decay=0.05)
step = CheckedStep()
before = new.freq_backbone.patch_embed1.proj.weight.detach().clone()
losses = []
for i in range(6):
    new.train()
    with torch.autocast(DEV, dtype=torch.float16):
        loss = new(X, M, L)["backward_loss"]
    step(loss / 2, opt, update_grad=i % 2 == 1)        # accumulation of 2, as on 2 GPUs
    if i % 2 == 1:
        opt.zero_grad()
    losses.append(loss.item())
check("4b training steps: loss falls, weights finite, frequency encoder updated",
      losses[-1] < losses[0] and all_finite(new) and step.skipped == 0
      and not torch.equal(before, new.freq_backbone.patch_embed1.proj.weight), f"{losses[0]:.4f} -> {losses[-1]:.4f}")

w = {k: v.clone() for k, v in new.named_parameters()}
stopped = 0
for i in range(MAX_CONSECUTIVE_SKIPS):
    opt.zero_grad()
    try:
        step(sum(q.sum() for q in new.freq_fusion.parameters()) * float("nan"), opt)
    except SystemExit:
        stopped = i + 1
check("4c NaN gradients: every update skipped, weights unchanged, stops at the limit",
      stopped == MAX_CONSECUTIVE_SKIPS and all(torch.equal(w[k], v) for k, v in new.named_parameters()))

print("\nALL CHECKS PASSED" if not FAIL else f"\n{len(FAIL)} CHECK(S) FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
