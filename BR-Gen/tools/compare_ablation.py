"""Compare evaluation runs (baseline vs. frequency-branch ablations) in one Markdown table.

Each run is a test.py log folder (<EVAL>/logs from test_slurm.sbatch) with one subfolder per dataset
(official_val, real, edited, Background, Stuff, LaMa, MAT, SDXL, BrushNet, PowerPaint).

Usage:
    python tools/compare_ablation.py \
        --run baseline=outputs/test_nfavit_verify/logs \
        --run freq+naa=outputs/test_freq_naa_fft/logs \
        --run freq+concat=outputs/test_freq_concat_fft/logs \
        --out outputs/ablation_freq_fft.md
The first --run is the reference for the "Δ" columns.
"""
import argparse
import json
import os

IOU, PF1, ACC = "test_pixel-level IOU", "test_pixel-level F1", "test_image-level Accuracy"
SECTIONS = [
    ("Overall (mani_val, 1,500 edited)", [("All edited", "edited")]),
    ("By region type", [("Stuff (stuff_val, 1,500)", "Stuff"), ("Background (background_val, 1,500)", "Background")]),
    ("By generator (slices of mani_val)", [("LaMa (280)", "LaMa"), ("MAT (291)", "MAT"), ("SDXL (309)", "SDXL"),
                                           ("BrushNet (310)", "BrushNet"), ("PowerPaint (310)", "PowerPaint")]),
]
BASELINE_TARGETS = {("Stuff", IOU): 0.871, ("SDXL", IOU): 0.899, ("BrushNet", IOU): 0.893}


def load(log_dir, name):
    path = os.path.join(log_dir, name, "log.txt")
    if not os.path.isfile(path):
        return None
    lines = [l for l in open(path, encoding="utf-8") if l.strip()]
    return json.loads(lines[-1]) if lines else None


def get(log_dir, name, key):
    d = load(log_dir, name)
    v = None if d is None else d.get(key)
    return float(v[0] if isinstance(v, (list, tuple)) else v) if v is not None else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=log_dir (first = reference)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = [r.split("=", 1) for r in a.run]
    ref_label, ref_dir = runs[0]

    def cell(i, d, name, key):
        v = get(d, name, key)
        if v is None:
            return "n/a"
        if i == 0:                                   # the reference run
            return f"{v:.3f}"
        r = get(ref_dir, name, key)
        return f"{v:.3f} ({v - r:+.3f})" if r is not None else f"{v:.3f}"

    metrics = (("IoU", IOU), ("F1", PF1), ("R@50", ACC))
    out = ["# Frequency-branch ablation on BR-Gen (official val splits)", "",
           f"Brackets: difference from **{ref_label}**. Threshold 0.5. IoU and F1 are pixel-level, averaged "
           "per edited image; R@50 = share of edited images detected as edited.", "",
           "| Subset | " + " | ".join(f"{m}: {l}" for m, _ in metrics for l, _ in runs) + " |",
           "|---|" + "---:|" * (len(metrics) * len(runs))]
    for title, rows in SECTIONS:
        out.append(f"| **{title}** |" + " |" * (len(metrics) * len(runs)))
        for label, name in rows:
            out.append(f"| {label} | " + " | ".join(cell(i, d, name, key) for _, key in metrics
                                                     for i, (_, d) in enumerate(runs)) + " |")

    out += ["", "## Side effects on real images and image-level detection", "",
            "| Metric | " + " | ".join(l for l, _ in runs) + " |", "|---|" + "---:|" * len(runs)]
    for label, name, key in (("Real R@50 (real_val)", "real", ACC),
                             ("Image F1 (real_val + mani_val)", "official_val", "test_image-level F1"),
                             ("AUC (real_val + mani_val)", "official_val", "test_image-level AUC")):
        out.append(f"| {label} | " + " | ".join(cell(i, d, name, key) for i, (_, d) in enumerate(runs)) + " |")

    checks = [f"{n} IoU {get(ref_dir, n, k):.3f} (target {t:.3f})" for (n, k), t in BASELINE_TARGETS.items()
              if get(ref_dir, n, k) is not None]
    out += ["", "## Notes", "",
            f"- Reference sanity check: {'; '.join(checks)}.",
            "- Every run is a single training run (seed 42). Per-generator rows have only 280-310 images, "
            "so differences of about 0.01 or less there should not be read as an effect without repeated "
            "seeds or a paired bootstrap over per-image scores.", ""]
    text = "\n".join(out)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
        print("wrote", a.out)
    print(text)


if __name__ == "__main__":
    main()
