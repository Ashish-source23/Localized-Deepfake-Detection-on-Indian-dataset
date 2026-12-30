"""Replay training from a checkpoint and catch the optimizer step that makes the weights NaN/Inf.

train.py and IMDLBenCo's training loop run unchanged. Two things are wrapped, both read-only:
  * the loss scaler: same calls in the same order (scale+backward, unscale_, step, update), with
    checks on the loss, gradients, weights and AdamW state around every optimizer step;
  * forward hooks that remember which modules produced a non-finite output for the current batch.

It takes exactly the arguments of train.py; use replay_slurm.sbatch. It stops
  * right after the first optimizer step that leaves a weight non-finite (full report written), or
  * before starting epoch $REPLAY_STOP_EPOCH (default 25).
Reports go to <output_dir>/replay_rank<r>.log, and replay_failure.json if a bad step is caught.

The checkpoint holds no random-number state, so augmentations and drop-path differ from the
original run: the failure may happen at another step, or not at all.
"""
import json
import math
import os
import sys
from collections import deque
from pathlib import Path

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
MAX_EVENTS = 40


def part(name):
    return name.split(".")[0]


def float_tensors(x):
    if torch.is_tensor(x):
        if x.is_floating_point():
            yield x
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from float_tensors(v)
    elif isinstance(x, dict):
        for v in x.values():
            yield from float_tensors(v)


def amax_map(named_tensors):
    """{name: largest |value|} with one device sync. NaN/Inf propagate into the value."""
    items = [(n, t) for n, t in named_tensors if t is not None and t.numel()]
    if not items:
        return {}
    values = torch.stack([t.detach().abs().amax().float() for _, t in items]).cpu().tolist()
    return {n: v for (n, _), v in zip(items, values)}


def non_finite(stats):
    return [n for n, v in stats.items() if not math.isfinite(v)]


def per_part_max(stats):
    out = {}
    for n, v in stats.items():
        p = part(n)
        if p not in out or not math.isfinite(v) or (math.isfinite(out[p]) and v > out[p]):
            out[p] = v
    return out


def by_part(names):
    out = {}
    for n in names:
        out[part(n)] = out.get(part(n), 0) + 1
    return out


class Monitor:
    def __init__(self, out_dir, rank=0):
        self.out_dir, self.rank = Path(out_dir), rank
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.epoch, self.micro, self.update = -1, 0, 0
        self.flags = []                       # (module name, all-finite flag) for the current batch
        self.history = deque(maxlen=20)       # summaries of the last optimizer steps
        self.events = {}

    def log(self, msg):
        line = f"[replay rank {self.rank}] {msg}"
        with open(self.out_dir / f"replay_rank{self.rank}.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        sys.stdout.write(line + "\n")         # not print(): IMDLBenCo silences print on rank != 0
        sys.stdout.flush()

    def event(self, kind, msg):
        self.events[kind] = self.events.get(kind, 0) + 1
        if self.events[kind] <= MAX_EVENTS:
            self.log(f"{kind} #{self.events[kind]}  epoch {self.epoch} data step {self.micro}: {msg}")

    def attach(self, model):
        """Register the forward hooks once (on the model inside DDP)."""
        if self.model is not None:
            return
        self.model = getattr(model, "module", model)
        for name, mod in self.model.named_modules():
            if name:
                mod.register_forward_hook(self._hook(name))

    def _hook(self, name):
        def fn(mod, inputs, output):
            if not self.model.training:
                return
            ok = [torch.isfinite(t).all() for t in float_tensors(output)]
            if ok:
                self.flags.append((name, torch.stack(ok).all()))
        return fn

    def first_bad_module(self):
        if not self.flags:
            return "no module outputs recorded"
        ok = torch.stack([f for _, f in self.flags]).cpu().tolist()
        for (name, _), good in zip(self.flags, ok):
            if not good:
                mod = dict(self.model.named_modules())[name]
                bad_weights = [n for n, t in mod.state_dict().items()
                               if t.is_floating_point() and not torch.isfinite(t).all()]
                note = (f"; its own weights/buffers are non-finite ({len(bad_weights)} tensors)"
                        if bad_weights else "; its weights/buffers are finite")
                return f"first module with non-finite output: {name} ({type(mod).__name__}){note}"
        return "every module output was finite (non-finite value arose outside the hooked modules)"

    def snapshot(self, optimizer):
        """Largest |value| of every weight and AdamW state tensor, and of every gradient."""
        named = list(self.model.named_parameters())
        grads = amax_map((n, p.grad) for n, p in named if p.grad is not None)
        weights = amax_map(named)
        state = {}
        for key in ("exp_avg", "exp_avg_sq"):
            state[key] = amax_map((n, optimizer.state[p].get(key)) for n, p in named if p in optimizer.state)
        return named, grads, weights, state

    def buffers_non_finite(self):
        return non_finite(amax_map((n, b) for n, b in self.model.named_buffers() if b.is_floating_point()))


def make_monitored_scaler(base, monitor):
    """Subclass of IMDLBenCo's NativeScalerWithGradNormCount with checks around the same calls."""

    class MonitoredScaler(base):
        def __call__(self, loss, optimizer, clip_grad=None, parameters=None, create_graph=False,
                     update_grad=True):
            assert clip_grad is None, "the BR-Gen recipe does not clip gradients"
            m = monitor
            if not torch.isfinite(loss.detach()).all():
                m.event("NON-FINITE LOSS", f"loss={loss.item()}  AMP scale={self._scaler.get_scale()}  "
                        f"{m.first_bad_module()}")
            m.flags = []
            self._scaler.scale(loss).backward(create_graph=create_graph)
            if not update_grad:
                m.micro += 1
                return None

            self._scaler.unscale_(optimizer)
            m.update += 1
            _, grads, weights, state = m.snapshot(optimizer)
            scale = self._scaler.get_scale()
            try:                      # what GradScaler itself decided (private API, report only)
                found = self._scaler._per_optimizer_states[id(optimizer)]["found_inf_per_device"]
                scaler_found_inf = bool(sum(v.item() for v in found.values()))
            except (AttributeError, KeyError):
                scaler_found_inf = None

            self._scaler.step(optimizer)
            self._scaler.update()

            _, _, weights_after, state_after = m.snapshot(optimizer)
            bad_g = non_finite(grads)
            bad_after = non_finite(weights_after)
            summary = {"epoch": m.epoch, "data_step": m.micro, "update": m.update, "loss": loss.item(),
                       "scale_before": scale, "scale_after": self._scaler.get_scale(),
                       "scaler_found_inf": scaler_found_inf, "non_finite_grad_tensors": len(bad_g),
                       "grad_max": per_part_max(grads), "weight_max_before": per_part_max(weights),
                       "weight_max_after": per_part_max(weights_after),
                       "exp_avg_max_before": per_part_max(state["exp_avg"]),
                       "exp_avg_sq_max_before": per_part_max(state["exp_avg_sq"]),
                       "exp_avg_sq_max_after": per_part_max(state_after["exp_avg_sq"])}
            m.history.append(summary)

            if bad_g:
                m.event("NON-FINITE GRADIENTS",
                        f"{len(bad_g)} tensors {by_part(bad_g)}, e.g. {bad_g[:3]}; GradScaler found_inf="
                        f"{scaler_found_inf}; AMP scale {scale} -> {summary['scale_after']}")
                if scaler_found_inf is False:
                    m.event("NOT DETECTED", "gradients are non-finite but GradScaler did not report them")
            bad_state = {k: non_finite(v) for k, v in state_after.items()}
            if any(bad_state.values()) and not m.events.get("NON-FINITE ADAMW STATE"):
                m.event("NON-FINITE ADAMW STATE",
                        "  ".join(f"{k}: {len(v)} {by_part(v)} e.g. {v[:3]}" for k, v in bad_state.items() if v))
            if m.update % 50 == 0:
                m.log(f"ok so far: epoch {m.epoch} data step {m.micro}  loss {summary['loss']:.4f}  AMP scale "
                      f"{scale}  max|grad| {max(grads.values(), default=0):.3g}  max exp_avg_sq "
                      f"{max(state['exp_avg_sq'].values(), default=0):.3g}")

            if bad_after:
                report = {"summary": summary, "history": list(m.history),
                          "weights_non_finite_after_step": bad_after,
                          "weights_non_finite_before_step": non_finite(weights),
                          "grads_non_finite": bad_g,
                          "adamw_non_finite_before_step": {k: non_finite(v) for k, v in state.items()},
                          "adamw_non_finite_after_step": bad_state,
                          "buffers_non_finite": m.buffers_non_finite(),
                          "grad_max_per_tensor": grads}
                if m.rank == 0:
                    with open(m.out_dir / "replay_failure.json", "w", encoding="utf-8") as f:
                        json.dump(report, f, indent=1)
                m.log(f"CAUGHT: optimizer step {m.update} (epoch {m.epoch}, data step {m.micro}) left "
                      f"{len(bad_after)} weight tensors non-finite {by_part(bad_after)}")
                m.log(f"  before the step: non-finite weights {len(report['weights_non_finite_before_step'])}, "
                      f"gradients {len(bad_g)}, AdamW state "
                      f"{ {k: len(v) for k, v in report['adamw_non_finite_before_step'].items()} }")
                m.log(f"  GradScaler found_inf={scaler_found_inf}  AMP scale {scale} -> {summary['scale_after']}  "
                      f"loss {summary['loss']}")
                m.log(f"  max|grad| per part: {summary['grad_max']}")
                m.log(f"  max exp_avg_sq per part before: {summary['exp_avg_sq_max_before']}")
                # Weights are synchronised between ranks, so every rank stops at this same step.
                raise SystemExit("replay stopped: bad optimizer step caught (see replay_failure.json)")
            m.micro += 1
            return None

    return MonitoredScaler


def main():
    import train  # BR-Gen/train.py, unchanged

    args, model_args = train.get_args_parser()
    assert args.output_dir and args.resume, "use replay_slurm.sbatch (needs --output_dir and --resume)"
    if os.path.abspath(os.path.dirname(args.resume)) == os.path.abspath(args.output_dir):
        sys.exit("ERROR: --output_dir must differ from the checkpoint's folder (nothing there may change)")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    stop_epoch = int(os.environ.get("REPLAY_STOP_EPOCH", "25"))
    monitor = Monitor(args.output_dir, int(os.environ.get("RANK", "0")))
    train.misc.NativeScalerWithGradNormCount = make_monitored_scaler(
        train.misc.NativeScalerWithGradNormCount, monitor)
    original_train_one_epoch = train.train_one_epoch

    def monitored_train_one_epoch(model, *a, **kw):
        # train.py calls train_one_epoch(model, data_loader, optimizer, device, epoch, loss_scaler, ...)
        epoch = a[3]
        if epoch >= stop_epoch:
            monitor.log(f"reached epoch {epoch} without a bad optimizer step. Events: {monitor.events or 'none'}")
            raise SystemExit(0)
        monitor.attach(model)
        monitor.epoch, monitor.micro, monitor.flags = epoch, 0, []
        monitor.log(f"starting epoch {epoch}")
        return original_train_one_epoch(model, *a, **kw)

    train.train_one_epoch = monitored_train_one_epoch
    train.main(args, model_args)


if __name__ == "__main__":
    main()
