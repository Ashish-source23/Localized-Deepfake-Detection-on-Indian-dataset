"""Plot training curves from an IMDLBenCo / NFA-ViT log.txt (one JSON dict per epoch).

Usage:
    python plot_training_log.py                       # reads ./log.txt, writes ./plots/
    python plot_training_log.py path/to/log.txt --out_dir plots --smooth 5

Produces:
    overview.png         2x2 summary: total loss, loss components, validation metric(s), learning rate
    loss_total.png       train total loss (raw + moving average)
    loss_components.png  mask vs. label loss
    val_<metric>.png     each test_* metric, best epoch marked
    learning_rate.png    LR schedule
    summary printed to the console
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")  # no display needed (works on the cluster too)
import matplotlib.pyplot as plt

# Validated categorical slots (light mode), assigned in fixed order.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    "lines.linewidth": 2, "font.size": 10,
})


def load_log(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Skipping malformed line {i}")
    rows.sort(key=lambda r: r["epoch"])
    return rows


def series(rows, key):
    """(epochs, values) for the rows that contain `key`."""
    pts = [(r["epoch"], r[key]) for r in rows if key in r]
    return [p[0] for p in pts], [p[1] for p in pts]


def moving_average(values, k):
    if k <= 1:
        return values
    # centered window, so the smoothed curve doesn't lag behind the raw one
    out, h = [], k // 2
    for i in range(len(values)):
        win = values[max(0, i - h): i + h + 1]
        out.append(sum(win) / len(win))
    return out


def pretty(key):
    return key.replace("train_", "").replace("test_", "").replace("predict_", "").replace("_", " ")


def plot_losses(ax, rows, keys, smooth, title):
    for i, key in enumerate(keys):
        x, y = series(rows, key)
        c = COLORS[i % len(COLORS)]
        ax.plot(x, y, color=c, alpha=0.25, linewidth=1)            # raw, recessive
        ys = moving_average(y, smooth)
        ax.plot(x, ys, color=c, label=pretty(key))                  # smoothed, primary
        ax.annotate(f"{pretty(key)}  {y[-1]:.4f}", (x[-1], ys[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    if len(keys) > 1:
        ax.legend(loc="upper right")
    ax.set_xlim(0, max(r["epoch"] for r in rows) * 1.18)  # room for end labels


def plot_metric(ax, rows, key, color):
    x, y = series(rows, key)
    ax.plot(x, y, color=color, marker="o", markersize=7,
            markeredgecolor="#fcfcfb", markeredgewidth=2)
    b = max(range(len(y)), key=y.__getitem__)
    ax.scatter([x[b]], [y[b]], s=140, facecolors="none", edgecolors=TEXT, linewidths=1.5, zorder=5)
    ax.annotate(f"best {y[b]:.4f} @ epoch {x[b]}", (x[b], y[b]), xytext=(0, -18),
                textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    if b != len(y) - 1:
        ax.annotate(f"latest {y[-1]:.4f}", (x[-1], y[-1]), xytext=(6, 4), textcoords="offset points",
                    fontsize=9, color=MUTED)
    ax.set_title(f"Validation {pretty(key)}")
    ax.set_xlabel("epoch")
    ax.set_ylabel(pretty(key))


def plot_lr(ax, rows):
    x, y = series(rows, "train_lr")
    ax.plot(x, y, color=COLORS[0])
    ax.set_title("Learning rate")
    ax.set_xlabel("epoch")
    ax.set_ylabel("lr")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))


def save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", default="log.txt")
    ap.add_argument("--out_dir", default="plots")
    ap.add_argument("--smooth", type=int, default=5, help="moving-average window in epochs (1 = off)")
    args = ap.parse_args()

    rows = load_log(args.log)
    if not rows:
        raise SystemExit(f"No entries in {args.log}")
    os.makedirs(args.out_dir, exist_ok=True)

    keys = sorted({k for r in rows for k in r})
    loss_keys = [k for k in keys if k.startswith("train_") and "loss" in k]
    total = [k for k in loss_keys if k == "train_predict_loss"] or loss_keys[:1]
    components = [k for k in loss_keys if k not in total]
    metric_keys = [k for k in keys if k.startswith("test_") and isinstance(rows[-1].get(k, 0.0), (int, float))]

    # ---- individual figures ----
    if total:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        plot_losses(ax, rows, total, args.smooth, "Training loss (total)")
        save(fig, args.out_dir, "loss_total.png")
    if components:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        plot_losses(ax, rows, components, args.smooth, "Training loss components")
        save(fig, args.out_dir, "loss_components.png")
    for i, k in enumerate(metric_keys):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        plot_metric(ax, rows, k, COLORS[(i + 2) % len(COLORS)])
        save(fig, args.out_dir, f"val_{pretty(k).replace(' ', '_')}.png")
    if any("train_lr" in r for r in rows):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        plot_lr(ax, rows)
        save(fig, args.out_dir, "learning_rate.png")

    # ---- overview ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    if total:
        plot_losses(axes[0, 0], rows, total, args.smooth, "Training loss (total)")
    if components:
        plot_losses(axes[0, 1], rows, components, args.smooth, "Training loss components")
    if metric_keys:
        plot_metric(axes[1, 0], rows, metric_keys[0], COLORS[2])
    else:
        axes[1, 0].text(0.5, 0.5, "no validation entries yet", ha="center", color=MUTED)
    plot_lr(axes[1, 1], rows)
    fig.suptitle(f"NFA-ViT training - {len(rows)} epochs logged (last: {rows[-1]['epoch']})",
                 x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEXT)
    save(fig, args.out_dir, "overview.png")

    # ---- console summary ----
    last = rows[-1]
    print(f"\nEpochs logged: {len(rows)} (0..{last['epoch']})")
    for k in loss_keys:
        x, y = series(rows, k)
        print(f"  {pretty(k):<12} first {y[0]:.4f}  last {y[-1]:.4f}  min {min(y):.4f} @ epoch {x[y.index(min(y))]}")
    for k in metric_keys:
        x, y = series(rows, k)
        print(f"  {pretty(k):<12} last {y[-1]:.4f}  best {max(y):.4f} @ epoch {x[y.index(max(y))]}")


if __name__ == "__main__":
    main()
