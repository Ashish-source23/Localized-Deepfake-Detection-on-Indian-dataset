"""Train NFA_ViT_Freq (NFA-ViT + frequency branch, concat fusion) without fp16 overflow.

Takes the arguments of train.py and runs its training loop, data pipeline, optimizer, schedule and
end-of-epoch NaN guards unchanged. Two things differ:
  * the model is always NFA_ViT_Freq (bfloat16/float32 forward, see model_zoo/nfa_vit/nfa_vit_freq.py);
  * GradScaler is replaced by CheckedStep. bfloat16 needs no loss scaling, and GradScaler has a gap:
    it checks gradients BEFORE dividing by the scale. After a long run of skipped steps the scale
    underflows, 1/scale becomes inf, and finite gradients turn into NaN (0 * inf) unnoticed, so one
    step writes NaN into every weight. CheckedStep tests exactly the gradients AdamW will use.

Use train_freq_slurm.sbatch, or pass TRAIN_SCRIPT=train_freq.py to train_slurm.sbatch.
"""
import sys
from pathlib import Path

import torch

MODEL = "NFA_ViT_Freq"
MAX_CONSECUTIVE_SKIPS = 20


class CheckedStep:
    """Drop-in for IMDLBenCo's NativeScalerWithGradNormCount: plain backward, and an optimizer step
    only if every gradient is finite. DDP gives all ranks the same gradients, so all ranks agree."""

    def __init__(self):
        self.skipped = 0
        self.consecutive = 0

    def __call__(self, loss, optimizer, clip_grad=None, parameters=None, create_graph=False,
                 update_grad=True):
        loss.backward(create_graph=create_graph)
        if not update_grad:
            return None
        params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        if clip_grad is not None:
            norm = torch.nn.utils.clip_grad_norm_(params, clip_grad)
        else:
            norm = torch.stack([p.grad.detach().norm() for p in params]).norm()
        # One flag per tensor, not the norm: a norm can overflow while every gradient is finite.
        if bool(torch.stack([torch.isfinite(p.grad).all() for p in params]).all()):
            optimizer.step()
            self.consecutive = 0
            return norm
        self.skipped += 1
        self.consecutive += 1
        n_bad = sum(not bool(torch.isfinite(p.grad).all()) for p in params)
        print(f"WARNING: {n_bad}/{len(params)} gradient tensors are non-finite (loss {loss.item():.4g}); "
              f"update skipped ({self.consecutive} in a row, {self.skipped} in total)", flush=True)
        if self.consecutive >= MAX_CONSECUTIVE_SKIPS:
            raise SystemExit(f"ERROR: {self.consecutive} updates in a row had non-finite gradients. "
                             f"Training stopped; the weights are still finite.")
        return norm

    def state_dict(self):
        return {"skipped": self.skipped, "consecutive": self.consecutive}

    def load_state_dict(self, state):
        self.skipped = state.get("skipped", 0)
        self.consecutive = state.get("consecutive", 0)


def check_resume(path):
    """The old fp16 concat checkpoints have the same keys and would load silently."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    trained = getattr(ckpt.get("args"), "model", None)
    if trained != MODEL:
        raise SystemExit(f"ERROR: {path} was trained as {trained}, not {MODEL}. Use a new output folder.")


def main():
    import train  # BR-Gen/train.py, unchanged

    sys.argv += ["--model", MODEL]        # the last --model wins over the one in train_slurm.sbatch
    args, model_args = train.get_args_parser()
    if args.resume:
        check_resume(args.resume)
    if args.if_not_amp and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        raise SystemExit("ERROR: this GPU has no bfloat16 support; add --if_not_amp to train in float32.")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    train.misc.NativeScalerWithGradNormCount = CheckedStep
    train.main(args, model_args)


if __name__ == "__main__":
    main()
