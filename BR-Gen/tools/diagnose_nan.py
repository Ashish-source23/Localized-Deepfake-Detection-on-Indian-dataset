"""Find out why a training run's loss became NaN/Inf. Read-only: nothing is saved over.

Part A (CPU): for each checkpoint, report non-finite tensors in the model weights and optimizer
state, the AMP loss-scale, and the largest |weight| per part of the model.

Part B (GPU, --forward): load checkpoints into the model in train mode and push training batches
through it in fp16 autocast (as in training) and in fp32. A forward hook on every module reports the
FIRST module whose output is non-finite, whether its inputs were still finite, and the peak
|activation| per part of the model (fp16 overflows above 65504). In fp16 it also runs backward
and reports non-finite gradients.

The batches follow the training order of --sampler_epoch (same DistributedSampler as train.py,
2 ranks), starting at --start_step. Augmentations are random, so they are not the exact training
tensors.

    python tools/diagnose_nan.py --ckpt_dir outputs/train_freq_concat_fft --epochs 20 25 145
    python tools/diagnose_nan.py --ckpt_dir outputs/train_freq_concat_fft --epochs 20 25 --forward
"""
import argparse
import math
import os
import sys
from collections import OrderedDict

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
FP16_MAX = 65504.0


def group(name):
    """Which part of the model a parameter/module name belongs to."""
    return name.split(".")[0]


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--epochs", type=int, nargs="+", default=[20, 25, 145])
    ap.add_argument("--forward", action="store_true", help="also run Part B (needs a GPU)")
    ap.add_argument("--train_json", default=os.path.join(REPO, "datasets", "official", "train.json"))
    ap.add_argument("--weights_dir", default=os.path.join(REPO, "model_zoo", "nfa_vit"))
    ap.add_argument("--freq_type", default="fft")
    ap.add_argument("--freq_block", type=int, default=8)
    ap.add_argument("--fusion", default="concat")
    ap.add_argument("--sampler_epoch", type=int, default=21, help="epoch whose image order is used")
    ap.add_argument("--start_step", type=int, default=340, help="first step (per rank) to test")
    ap.add_argument("--steps", type=int, default=50, help="number of steps per rank")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--no_backward", action="store_true")
    ap.add_argument("--device", default="cuda", help="cpu is only for testing this script")
    return ap.parse_args()


# ------------------------------------------------------------------------------------------------
# Part A
def tensors_in(obj, prefix=""):
    if torch.is_tensor(obj):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from tensors_in(v, f"{prefix}.{k}" if prefix else str(k))


def inspect_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    print(f"\n=== A. {os.path.basename(path)}  (keys: {list(ck.keys())})")

    bad, peak, total_bad = [], OrderedDict(), OrderedDict()
    for name, t in ck["model"].items():
        if not t.is_floating_point():
            continue
        g = group(name)
        n_bad = int((~torch.isfinite(t)).sum())
        if n_bad:
            bad.append((name, n_bad, t.numel()))
            total_bad[g] = total_bad.get(g, 0) + 1
        fin = t[torch.isfinite(t)]
        if fin.numel():
            v = fin.abs().max().item()
            if v >= peak.get(g, (0.0, ""))[0]:
                peak[g] = (v, name)
    print(f"  model tensors with NaN/Inf: {len(bad)}" + (f"  by part: {dict(total_bad)}" if bad else ""))
    for name, n_bad, n in bad[:15]:
        print(f"    {name}: {n_bad}/{n} non-finite")
    print("  largest finite |value| per part (weights and buffers):")
    for g, (v, name) in peak.items():
        print(f"    {g:<16} {v:12.4g}   ({name})")

    opt_bad = [n for n, t in tensors_in(ck.get("optimizer", {}).get("state", {}))
               if t.is_floating_point() and not torch.isfinite(t).all()]
    print(f"  optimizer state tensors with NaN/Inf: {len(opt_bad)}  {opt_bad[:5]}")
    scaler = ck.get("scaler")
    if isinstance(scaler, dict):
        print(f"  AMP loss scale: {scaler.get('scale')}   growth tracker: {scaler.get('_growth_tracker')}")
    return ck, bool(bad)


# ------------------------------------------------------------------------------------------------
# Part B
def flat_tensors(x):
    if torch.is_tensor(x):
        if x.is_floating_point() or x.is_complex():
            yield x
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from flat_tensors(v)
    elif isinstance(x, dict):
        for v in x.values():
            yield from flat_tensors(v)


def amax(x):
    """Largest |value| over all float tensors in x as a 0-d tensor (NaN/Inf propagate); None if none."""
    vals = [t.detach().abs().amax().float() for t in flat_tensors(x) if t.numel()]
    return torch.stack(vals).amax() if vals else None


class Recorder:
    """Records (module, peak |output|, peak |input|) in the order modules finish."""

    def __init__(self, model):
        self.records, self.handles = [], []
        for name, mod in model.named_modules():
            if name:
                self.handles.append(mod.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def fn(mod, inputs, output):
            out = amax(output)
            if out is not None:
                self.records.append((name, type(mod).__name__, out, amax(inputs)))
        return fn

    def pop(self):
        rec, self.records = self.records, []
        if not rec:
            return []
        outs = torch.stack([r[2] for r in rec]).cpu().tolist()
        has_in = [i for i, r in enumerate(rec) if r[3] is not None]
        ins = dict(zip(has_in, torch.stack([rec[i][3] for i in has_in]).cpu().tolist())) if has_in else {}
        return [(r[0], r[1], outs[i], ins.get(i)) for i, r in enumerate(rec)]


def build_batches(args):
    import albumentations as albu
    from IMDLBenCo.datasets import JsonDataset
    from IMDLBenCo.registry import POSTFUNCS
    from IMDLBenCo.transforms import RandomCopyMove, RandomInpainting

    # Same list as train_transform in train.py.
    train_transform = albu.Compose([
        albu.RandomScale(scale_limit=0.2, p=1),
        RandomCopyMove(p=0.1),
        RandomInpainting(p=0.1),
        albu.HorizontalFlip(p=0.5),
        albu.VerticalFlip(p=0.5),
        albu.RandomBrightnessContrast(brightness_limit=(-0.1, 0.1), contrast_limit=0.1, p=1),
        albu.ImageCompression(quality_lower=70, quality_upper=100, p=0.2),
        albu.RandomRotate90(p=0.5),
        albu.GaussianBlur(blur_limit=(3, 7), p=0.2),
    ])
    name = "nfa_vit_post_func"
    post = POSTFUNCS.get(name) if POSTFUNCS.has(name) else None
    data = JsonDataset(args.train_json, is_padding=False, is_resizing=True, output_size=(512, 512),
                       common_transforms=train_transform, edge_width=None, post_funcs=post)
    per_rank = []
    for rank in range(2):
        s = torch.utils.data.DistributedSampler(data, num_replicas=2, rank=rank, shuffle=True)
        s.set_epoch(args.sampler_epoch)
        idx = list(s)[args.start_step * args.batch_size:(args.start_step + args.steps) * args.batch_size]
        per_rank.append(idx)
    # alternate ranks: step k rank 0, step k rank 1, ...
    order = []
    for k in range(0, len(per_rank[0]), args.batch_size):
        for rank in range(2):
            order.append((args.start_step + k // args.batch_size, rank, per_rank[rank][k:k + args.batch_size]))
    loader = torch.utils.data.DataLoader(data, batch_sampler=[o[2] for o in order],
                                         num_workers=args.num_workers, pin_memory=False)
    return order, loader


def report_first_bad(records, model):
    for i, (name, kind, out, inp) in enumerate(records):
        if not math.isfinite(out):
            bad_weights = [n for n, t in dict(model.named_modules())[name].state_dict().items()
                           if t.is_floating_point() and not torch.isfinite(t).all()]
            if bad_weights:
                origin = (f"its OWN weights are already non-finite ({len(bad_weights)} tensors), so this "
                          "does NOT show where the NaN started during training")
            elif inp is not None and math.isfinite(inp):
                origin = ("its inputs and weights are finite -> the non-finite value is created INSIDE "
                          "this module")
            else:
                origin = "its input was already non-finite -> created just before it, inside the parent module"
            print(f"    first non-finite output: {name} ({kind}); {origin}")
            print("    modules that finished just before it (peak |output|):")
            for n, k, o, _ in records[max(0, i - 8):i]:
                print(f"      {n:<55} {k:<22} {o:.4g}")
            return name
    return None


def run_forward(args, ckpt_paths):
    from model_zoo.nfa_vit.nfa_vit import NFA_ViT

    dev = torch.device(args.device)
    if dev.type == "cuda":
        assert torch.cuda.is_available(), "Part B needs a GPU: submit diagnose_slurm.sbatch"
    amp_dtype = torch.float16 if dev.type == "cuda" else torch.bfloat16
    order, loader = build_batches(args)
    batches = []                                   # same tensors for every checkpoint and precision
    for (step, rank, _), batch in zip(order, loader):
        # clone: keeping ~100 worker batches alive in shared memory can exhaust it
        batches.append((step, rank, {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}))
    print(f"\nprepared {len(batches)} batches (epoch-{args.sampler_epoch} order, steps "
          f"{args.start_step}-{args.start_step + args.steps - 1}, both ranks)")

    w = args.weights_dir
    for path in ckpt_paths:
        model = NFA_ViT(os.path.join(w, "noiseprint.pth"),
                        os.path.join(w, "segformer_b0_backbone_weights.pth"),
                        os.path.join(w, "segformer_b2_backbone_weights.pth"),
                        use_freq_branch="true", freq_type=args.freq_type,
                        freq_block=args.freq_block, fusion=args.fusion)
        state = torch.load(path, map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(state, strict=True)
        model.to(dev)
        rec = Recorder(model)

        for precision in ("fp16", "fp32"):
            model.load_state_dict(state, strict=True)  # train mode updates BN buffers: start clean
            model.train()
            print(f"\n=== B. {os.path.basename(path)}  {precision}")
            peaks, n_bad, shown, grad_bad_batches = OrderedDict(), 0, False, 0
            for i, (step, rank, batch) in enumerate(batches):
                data = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                backward = precision == "fp16" and not args.no_backward
                torch.manual_seed(1000 + i)            # same drop-path masks in fp16 and fp32
                with torch.set_grad_enabled(backward):
                    with torch.autocast(dev.type, dtype=amp_dtype, enabled=precision == "fp16"):
                        out = model(**data)
                records = rec.pop()
                for name, _, o, _ in records:
                    if math.isfinite(o):
                        g = group(name)
                        if o > peaks.get(g, (0.0, ""))[0]:
                            peaks[g] = (o, name)
                loss = out["backward_loss"]
                bad_here = not torch.isfinite(loss) or any(not math.isfinite(r[2]) for r in records)
                if bad_here:
                    n_bad += 1
                    if not shown:
                        print(f"  non-finite at step {step} rank {rank} (loss {loss.item()})")
                        report_first_bad(records, model)
                        shown = True
                elif backward:
                    loss.backward()
                    rec.pop()
                    bad_g = [n for n, p in model.named_parameters()
                             if p.grad is not None and not torch.isfinite(p.grad).all()]
                    if bad_g:
                        if not grad_bad_batches:
                            print(f"  non-finite GRADIENTS (finite forward) at step {step} rank {rank}: "
                                  f"{len(bad_g)} tensors, e.g. {bad_g[:4]}")
                        grad_bad_batches += 1
                    model.zero_grad(set_to_none=True)
                del out, loss, data
            print(f"  batches with non-finite forward: {n_bad}/{len(batches)}"
                  + ("" if precision == "fp32" or args.no_backward else
                     f";  finite forward but non-finite gradients: {grad_bad_batches}"))
            print(f"  peak finite |activation| per part (fp16 limit {FP16_MAX:.0f}):")
            for g, (v, name) in peaks.items():
                flag = "   <-- near/above fp16 limit" if v > 0.25 * FP16_MAX else ""
                print(f"    {g:<16} {v:12.4g}   ({name}){flag}")
        for h in rec.handles:
            h.remove()
        del model
        torch.cuda.empty_cache()


def main():
    args = get_args()
    paths = []
    for e in args.epochs:
        p = os.path.join(args.ckpt_dir, f"checkpoint-{e}.pth")
        if os.path.isfile(p):
            paths.append(p)
        else:
            print(f"(missing, skipped: {p})")
    if not paths:
        sys.exit("No checkpoints found.")

    weights_bad = {}
    for p in paths:
        _, weights_bad[p] = inspect_checkpoint(p)
    print("\nPart A summary: " + ", ".join(
        f"{os.path.basename(p)} {'HAS NaN/Inf weights' if b else 'weights all finite'}"
        for p, b in weights_bad.items()))

    if args.forward:
        run_forward(args, paths)
    print("\ndone")


if __name__ == "__main__":
    main()
