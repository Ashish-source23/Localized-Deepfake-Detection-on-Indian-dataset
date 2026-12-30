"""Correctness checks for the frequency-branch ablation (CPU is enough, ~1 min).

    python tools/check_freq_branch.py [--orig_pkg_dir DIR]

--orig_pkg_dir: a folder holding an untouched copy of model_zoo/nfa_vit as package `nfa_vit_orig`.
If given, the flag-off model is compared against it (same parameters, same outputs, same grads).

Checks
  1. flag off == original model: identical state_dict (keys, shapes, values), forward and grads.
  2. the _Inject image backbone with no hook == the original image backbone, exactly.
  3. naa: runs; masks are the union of noise and frequency masks; frequency encoder gets no grads.
  4. concat: at initialisation the output equals the baseline output exactly (zero-init 1x1 convs);
     the 1x1 convs get gradients, and once they are non-zero the frequency encoder does too.
  5. transforms: right shape, finite, standardised; fft/dct tiles stay local; haar is local.
"""
import argparse
import copy
import os
import sys
import tempfile

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--orig_pkg_dir", default=None)
ap.add_argument("--size", type=int, default=128)
args = ap.parse_args()

from model_zoo.nfa_vit import nfa_vit as cur                                  # noqa: E402
from model_zoo.nfa_vit.DnCNN import DnCNN                                     # noqa: E402
from model_zoo.nfa_vit.noisebackbone_segformer_b0 import MixVisionTransformer_b0  # noqa: E402
from model_zoo.nfa_vit.imagebackbone_segformer_b2 import MixVisionTransformer_b2  # noqa: E402
from model_zoo.nfa_vit.freq_branch import FrequencyTransform, MixVisionTransformer_b2_Inject  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAIL.append(name)


# ---- stand-in pretrained weights (random, deterministic) -------------------------------------
tmp = tempfile.mkdtemp()
torch.manual_seed(123)
W = {"np": os.path.join(tmp, "np.pth"), "b0": os.path.join(tmp, "b0.pth"), "b2": os.path.join(tmp, "b2.pth")}
torch.save(DnCNN(nplanes_in=3, nplanes_out=1, features=64, kernel=3, depth=17, activation="relu",
                 lastact="linear", residual=True, bn=True).layers.state_dict(), W["np"])
torch.save(MixVisionTransformer_b0(in_chans=3).state_dict(), W["b0"])
torch.save(MixVisionTransformer_b2(in_chans=3).state_dict(), W["b2"])


def build(cls=cur.NFA_ViT, seed=42, **kw):
    torch.manual_seed(seed)
    return cls(W["np"], W["b0"], W["b2"], **kw)


S = args.size
torch.manual_seed(0)
X = torch.randn(2, 3, S, S)
M = (torch.rand(2, 1, S, S) > 0.7).float()
L = torch.tensor([1, 0])


def run(model, train=False, seed=7):
    model.train(train)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    out = model(X, M, L)
    out["backward_loss"].backward()
    return out


def same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    if sa.keys() != sb.keys():
        return False, f"key sets differ: {sorted(set(sa) ^ set(sb))[:5]}"
    bad = [k for k in sa if sa[k].shape != sb[k].shape or not torch.equal(sa[k], sb[k])]
    return not bad, f"{len(sa)} tensors" if not bad else f"differ: {bad[:5]}"


def same_out(o1, o2):
    return all(torch.equal(o1[k], o2[k]) for k in ("backward_loss", "pred_mask", "pred_label"))


def same_grads(a, b):
    ga = {n: p.grad for n, p in a.named_parameters()}
    gb = {n: p.grad for n, p in b.named_parameters()}
    for n in ga:
        x, y = ga[n], gb.get(n)
        if (x is None) != (y is None) or (x is not None and not torch.equal(x, y)):
            return False, n
    return True, f"{sum(g is not None for g in ga.values())} tensors with grads"


# ---- 1. flag off == original --------------------------------------------------------------------
base = build()
# A train-mode forward updates BatchNorm running stats (in the noise extractor), so keep an
# untouched copy for every later "same as baseline" comparison.
pristine = copy.deepcopy(base)
if args.orig_pkg_dir:
    sys.path.insert(0, args.orig_pkg_dir)
    from nfa_vit_orig.nfa_vit import NFA_ViT as Orig                         # noqa: E402
    orig = build(Orig)
    ok, d = same_state(base, orig); check("1a flag off: state_dict identical to original", ok, d)
    for train in (False, True):
        o1, o2 = run(base, train), run(orig, train)
        check(f"1b flag off: outputs identical to original ({'train' if train else 'eval'} mode)",
              same_out(o1, o2), f"loss {o1['backward_loss'].item():.6f}")
        ok, d = same_grads(base, orig)
        check(f"1c flag off: gradients identical to original ({'train' if train else 'eval'} mode)", ok, d)
else:
    print("[SKIP] 1  (no --orig_pkg_dir given)")
off_default = build(use_freq_branch="false")
ok, d = same_state(pristine, off_default); check("1d use_freq_branch=false == default", ok, d)
check("1e flag off builds no frequency modules",
      not any(k.startswith(("freq_", )) for k in base.state_dict()), "")

# ---- 2. _Inject backbone without hook == original backbone -----------------------------------
torch.manual_seed(5); b2 = MixVisionTransformer_b2(in_chans=3, sparse_rate=2)
torch.manual_seed(5); b2i = MixVisionTransformer_b2_Inject(in_chans=3, sparse_rate=2)
ok, d = same_state(b2, b2i); check("2a _Inject backbone: same parameters and init", ok, d)
with torch.no_grad():
    _, masks = base.noise_backbone(base.noise_extractor(X))
    b2.eval(), b2i.eval()
    f1, f2 = b2(X, masks), b2i(X, masks)
check("2b _Inject backbone without hook: identical features",
      all(torch.equal(a, b) for a, b in zip(f1, f2)), "")

# ---- 3. naa ----------------------------------------------------------------------------------
for ft in ("fft", "dct", "haar"):
    m = build(use_freq_branch="true", fusion="naa", freq_type=ft)
    o = run(m, train=True)
    ok_shape = o["pred_mask"].shape == M.shape and torch.isfinite(o["backward_loss"])
    fb = [p.grad for p in m.freq_backbone.parameters()]
    check(f"3a naa/{ft}: forward+backward ok, frequency encoder gets no gradient",
          ok_shape and all(g is None for g in fb), f"loss {o['backward_loss'].item():.4f}")
m = build(use_freq_branch="true", fusion="naa", freq_type="fft").eval()
with torch.no_grad():
    nz = m.noise_extractor(X)
    _, nm = m.noise_backbone(nz)
    _, fm = m.freq_backbone(m.freq_transform(X))
dens = [(n.mean().item(), torch.maximum(n, f).mean().item()) for n, f in zip(nm, fm)]
check("3b naa: union mask keeps >= the noise mask's keys (never fewer)",
      all(u >= n for n, u in dens), " ".join(f"s{i+1}:{n:.2f}->{u:.2f}" for i, (n, u) in enumerate(dens)))
shared = {k: v for k, v in m.state_dict().items() if not k.startswith("freq_")}
check("3c naa: baseline parts initialised exactly as the baseline",
      all(torch.equal(v, pristine.state_dict()[k]) for k, v in shared.items()), f"{len(shared)} tensors")

# ---- 4. concat -------------------------------------------------------------------------------
c = build(use_freq_branch="true", fusion="concat", freq_type="fft")
check("4a concat: baseline parts initialised exactly as the baseline",
      all(torch.equal(v, pristine.state_dict()[k]) for k, v in c.state_dict().items() if not k.startswith("freq_")), "")
oc, ob = run(c, train=False), run(copy.deepcopy(pristine), train=False)
check("4b concat at init: outputs identical to baseline (zero-init fusion)", same_out(oc, ob),
      f"loss {oc['backward_loss'].item():.6f} vs {ob['backward_loss'].item():.6f}")
pg = [p.grad for p in c.freq_fusion.parameters()]
check("4c concat: fusion 1x1 convs receive gradients", all(g is not None and g.abs().sum() > 0 for g in pg))
with torch.no_grad():
    for p in c.freq_fusion.proj:
        p.weight.normal_(0, 1e-3)
run(c, train=False)
fg = [p.grad for p in c.freq_backbone.parameters()]
check("4d concat: frequency encoder trains once the fusion is non-zero",
      sum(g is not None and g.abs().sum() > 0 for g in fg) > 0.9 * len(fg), f"{len(fg)} tensors")
check("4e concat: noise branch still gets no gradient (as in the baseline)",
      all(p.grad is None for p in c.noise_backbone.parameters()))

# ---- 5. transforms ---------------------------------------------------------------------------
for ft in ("fft", "dct", "haar"):
    t = FrequencyTransform(ft, 8)
    f = t(X)
    check(f"5a {ft}: shape {tuple(f.shape)}, finite, standardised",
          f.shape == X.shape and torch.isfinite(f).all() and abs(f.mean().item()) < 1e-4
          and abs(f.std(dim=(-2, -1)).mean().item() - 1) < 1e-2)
torch.manual_seed(1)
BUMP = torch.randn(2, 3, 8, 8)                         # random, so every frequency changes
for ft in ("fft", "dct", "haar"):
    t = FrequencyTransform(ft, 8)
    t._standardise = lambda f: f                     # look at the raw map
    X2 = X.clone(); X2[:, :, 16:24, 32:40] += BUMP     # change one 8x8 tile
    diff = (t(X2) - t(X)).abs().sum(dim=(0, 1)) > 1e-6
    rows, cols = diff.any(1).nonzero().flatten(), diff.any(0).nonzero().flatten()
    inside = rows.min() >= 16 and rows.max() < 24 and cols.min() >= 32 and cols.max() < 40
    check(f"5b {ft}: changing one 8x8 tile changes the map only inside that tile", bool(inside),
          f"rows {rows.min().item()}-{rows.max().item()}, cols {cols.min().item()}-{cols.max().item()}")
tg = FrequencyTransform("fft", 0); tg._standardise = lambda f: f
X2 = X.clone(); X2[:, :, 16:24, 32:40] += BUMP
frac = ((tg(X2) - tg(X)).abs() > 1e-6).float().mean().item()
print(f"[INFO] global fft (freq_block=0): one 8x8 tile changes {frac:.0%} of the map -> not spatially aligned")

# ---- size --------------------------------------------------------------------------------------
n = lambda mod: sum(p.numel() for p in mod.parameters())
nt = lambda mod: sum(p.numel() for p in mod.parameters() if p.requires_grad)
naa = build(use_freq_branch="true", fusion="naa")
print(f"[INFO] parameters  baseline {n(base)/1e6:.2f} M (trainable {nt(base)/1e6:.2f} M) | "
      f"naa {n(naa)/1e6:.2f} M (trainable {nt(naa)/1e6:.2f} M) | concat {n(c)/1e6:.2f} M (trainable {nt(c)/1e6:.2f} M)")

print("\nALL CHECKS PASSED" if not FAIL else f"\n{len(FAIL)} CHECK(S) FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
