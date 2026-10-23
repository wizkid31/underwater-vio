"""
Put the evaluation results of several runs side by side.

    python src/compare.py                              # every run that has metrics.csv
    python src/compare.py imu_v1 cam_v1 fused_v1       # chosen runs
    python src/compare.py --group                      # average runs that differ only by seed
                                                       # (names ending _s0, _s1, _s2 ...)
    python src/compare.py --group runs... --seqs arch03 arch03cal --out calib
                                                       # only these sequences -> results/comparison_calib.*

Prints a table and saves results/comparison.csv + results/comparison.png
With --group, each number is "mean ± std" over seeds.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# plotted (same meaning on both sites); the 0.25 s step errors are printed too (harbour only)
METRICS = [("trans1s_cm", "1-s error: translation (cm)"), ("rot1s_deg", "1-s error: rotation (deg)"),
           ("ATE_m", "ATE (m)"), ("drift_pct", "drift (% of distance)")]
EXTRA = ["trans_cm", "rot_deg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--group", action="store_true")
    ap.add_argument("--seqs", nargs="+", default=None, help="only show these sequences")
    ap.add_argument("--out", default="", help="suffix for the output files")
    a = ap.parse_args()
    group = a.group
    names = a.runs or sorted(p.parent.name for p in (ROOT / "runs").glob("*/metrics.csv"))

    frames = []
    for n in names:
        f = ROOT / "runs" / n / "metrics.csv"
        if not f.exists():
            print(f"(no metrics for {n}: run evaluate.py first)")
            continue
        df = pd.read_csv(f, dtype={"seq": str})
        frames.append(df.drop_duplicates(subset=["seq", "method"], keep="last"))
    if not frames:
        return
    df = pd.concat(frames)
    if a.seqs:
        df = df[df.seq.isin(a.seqs)]

    model = df[df.method == "model"].copy()
    base = df[df.method == "baseline"].copy()
    base["run"], base["mode"] = "baseline", "-"
    model["group"] = model.run.str.replace(r"_s\d+$", "", regex=True) if group else model.run
    base["group"] = "baseline"
    allr = pd.concat([model, base])

    cols = [m for m, _ in METRICS] + [c for c in EXTRA if c in allr.columns]
    cols = [c for c in cols if c in allr.columns]
    agg = allr.groupby(["group", "mode", "seq"])[cols].agg(["mean", "std", "count"]).reset_index()
    table = pd.DataFrame({"run": agg["group"], "mode": agg["mode"], "seq": agg["seq"],
                          "n_seeds": agg[(cols[0], "count")] if group else 1})
    for m in cols:
        table[m] = agg[(m, "mean")].round(3)
        if group:
            table[m + "_std"] = agg[(m, "std")].fillna(0).round(3)
    order = {q: i for i, q in enumerate(a.seqs or sorted(table.seq.unique()))}
    table = table.assign(_o=table.seq.map(order)).sort_values(["_o", "run"]).drop(columns="_o")

    show = table.copy()
    if group:
        for m in cols:
            show[m] = show[m].map("{:.2f}".format) + " ± " + show[m + "_std"].map("{:.2f}".format)
        show = show[["run", "mode", "seq", "n_seeds"] + cols]
    else:
        show = show[["run", "mode", "seq"] + cols]
    print(show.to_string(index=False))

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stem = f"comparison_{a.out}" if a.out else "comparison"
    table.to_csv(out / f"{stem}.csv", index=False)

    seqs = list(dict.fromkeys(table.seq))
    runs = list(dict.fromkeys(table.run))
    fig, axes = plt.subplots(1, 4, figsize=(max(18, 1.1 * len(seqs) * 2), 4.5))
    w = 0.8 / len(runs)
    for ax, (m, title) in zip(axes, METRICS):
        if m not in table.columns:
            ax.set_visible(False); continue
        for i, r in enumerate(runs):
            sub = [table[(table.run == r) & (table.seq == s)] for s in seqs]
            vals = [x[m].mean() if len(x) else float("nan") for x in sub]
            errs = [x[m + "_std"].mean() if (group and len(x)) else 0 for x in sub]
            ax.bar([x + i * w for x in range(len(seqs))], vals, w, yerr=errs if group else None,
                   capsize=3, label=r)
        ax.set_xticks([x + w * (len(runs) - 1) / 2 for x in range(len(seqs))])
        ax.set_xticklabels([f"harb{s}" if s.isdigit() else s for s in seqs],
                           rotation=45, ha="right", fontsize=8)
        ax.set_title(title); ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{stem}.png", dpi=110)
    print(f"\nSaved {out / (stem + '.csv')} and {out / (stem + '.png')}")


if __name__ == "__main__":
    main()