"""Cross-validation report from whatever runs have finished (development folds only).

Writes data/processed/harbor/stage3/CV_REPORT.md. Safe to run at any time; folds that
have not finished are listed as pending. Never reads seq03 or seq06 results.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S3 = ROOT / "data" / "processed" / "harbor" / "stage3"
FOLDS = (1, 2, 4, 5, 7)
VARIANTS = ("baseline", "clahe", "reverse")


def load(name, fold):
    p = S3 / "runs" / name / "final_metrics.json"
    return json.load(open(p))[str(fold)] if p.exists() else None


MIN_N_FOR_CI = 40  # two bootstrap blocks of 20 steps; fewer gives a meaningless interval


def ci(v, n=None):
    if n is not None and n < MIN_N_FOR_CI:
        return "(too few for an interval)"
    return f"[{v[0]:.2f}, {v[1]:.2f}]"


def main():
    avg = json.load(open(S3 / "references" / "average_motion_metrics.json"))
    cla = json.load(open(S3 / "references" / "classical_metrics.json"))
    runs = {(v, s, f): load(f"fold{f:02d}_{v}_s{s}", f) for v in VARIANTS for s in (0, 1) for f in FOLDS}
    base = {f: runs[("baseline", 0, f)] for f in FOLDS}
    done = [f for f in FOLDS if base[f]]
    out = ["# Cross-validation report (development folds)", "",
           f"Baseline seed 0 finished for: {', '.join(f'seq{f:02d}' for f in done) or 'none'}; "
           f"pending: {', '.join(f'seq{f:02d}' for f in FOLDS if f not in done) or 'none'}.",
           "Each row is a held-out sequence scored by a model trained on the other four. seq03 and seq06 are not used here.", ""]

    out += ["## 1. Per-step errors vs references", "",
            "| Held-out | Model translation (cm), 95% CI | Avg-motion translation | Model rotation (deg), 95% CI | Avg-motion rotation | Classical rotation (coverage) | Beats avg-motion on both |",
            "|---|---|---|---|---|---|---|"]
    for f in done:
        a, r, c = base[f]["all"], avg[str(f)]["all"], cla[str(f)]
        both = a["trans_err_mean_m"] < r["trans_err_mean_m"] and a["rot_err_mean_deg"] < r["rot_err_mean_deg"]
        out.append(f"| seq{f:02d} | {a['trans_err_mean_m'] * 100:.2f} {ci(np.array(a['trans_err_mean_ci']) * 100)} | "
                   f"{r['trans_err_mean_m'] * 100:.2f} | {a['rot_err_mean_deg']:.2f} {ci(a['rot_err_mean_ci'])} | "
                   f"{r['rot_err_mean_deg']:.2f} | {c['rot_err_mean_deg']:.2f} ({c['coverage']:.0%}) | {'yes' if both else 'no'} |")
    out += ["", "Classical rotation is only over the steps it could estimate (its coverage); it gives no translation size.", ""]

    out += ["## 2. Trajectory error: raw vs scale-aligned (reported separately)", "",
            "Raw keeps the predicted scale (rigid alignment only). Scale-aligned fits the best scale per segment, so it "
            "measures trajectory shape and hides any scale error; it never replaces the raw figure.", "",
            "| Held-out | Raw ATE (m) | Avg-motion raw | Scale-aligned ATE (m) | Avg-motion scale-aligned |", "|---|---|---|---|---|"]
    for f in done:
        t, r = base[f]["trajectory"], avg[str(f)]["trajectory"]
        out.append(f"| seq{f:02d} | {t['ate_raw_rmse_m']:.2f} | {r['ate_raw_rmse_m']:.2f} | "
                   f"{t['ate_scale_aligned_rmse_m']:.2f} | {r['ate_scale_aligned_rmse_m']:.2f} |")
    out.append("")

    out += ["## 3. Scale diagnostics (seq01 vs the other folds)", "",
            "s is the factor that makes s x predicted translation best match ground truth (s > 1: predictions too small). "
            "If seq01's labels were inflated by about 20% relative to the other sequences, a model trained on the others "
            "would show s near 1.2 on seq01. Even then, s alone cannot separate label scale from poor motion estimation "
            "(hazy images can also make predictions too small), so it is read together with direction error and the "
            "clean-subset errors.",
            "",
            "s also shrinks when predicted directions are poor, because it uses the dot product of predicted and true "
            "translations. The step-size ratio (mean true step length / mean predicted step length) was added after "
            "seq01's result to separate magnitude from direction; it is supplementary, not a replacement for s.", "",
            "| Held-out | s (95% CI) | Step-size ratio true/pred | Mean predicted step (cm) | Mean true step (cm) | Translation error before / after s (cm) | Direction error median (deg) | Clean-subset translation (cm), n |",
            "|---|---|---|---|---|---|---|---|"]
    for f in done:
        sc, fl = base[f]["scale"], base[f]["flag_groups"]["clean"]
        clean = f"{fl['trans_err_mean_m'] * 100:.2f}, n={fl['n']}" if fl.get("n") else "n=0"
        out.append(f"| seq{f:02d} | {sc['s']:.2f} {ci(sc['ci95'])} | {sc['gt_step_mean_m'] / sc['pred_step_mean_m']:.2f} | "
                   f"{sc['pred_step_mean_m'] * 100:.2f} | "
                   f"{sc['gt_step_mean_m'] * 100:.2f} | {sc['trans_err_mean_before_m'] * 100:.2f} / "
                   f"{sc['trans_err_mean_after_m'] * 100:.2f} | {base[f]['all']['dir_err_median_deg']:.1f} | {clean} |")
    out += ["", "Scale evidence, kept separate as agreed:",
            "- **Metric vertical scale:** supported (stage 1 pressure fit, slope 1.00-1.11 in all sequences).",
            "- **No stretching between axes:** supported (stage 1 image-based test, factor 0.98-1.05).",
            "- **Independent verification of absolute 3D scale:** none. The board's printed size is unknown; seq01's board "
            "measures about 20% larger than in seq03/05/06/07 (unresolved).", ""]

    out += ["## 4. Errors by image-quality flag (diagnostic)", "",
            "Steps grouped by their two frames; groups don't overlap. Small groups are not evidence either way.", "",
            "| Held-out | Group | n | Translation (cm), 95% CI | Rotation (deg), 95% CI |", "|---|---|---|---|---|"]
    for f in done:
        for g, v in base[f]["flag_groups"].items():
            if v.get("n"):
                out.append(f"| seq{f:02d} | {g} | {v['n']} | {v['trans_err_mean_m'] * 100:.2f} "
                           f"{ci(np.array(v['trans_err_mean_ci']) * 100, v['n'])} | {v['rot_err_mean_deg']:.2f} "
                           f"{ci(v['rot_err_mean_ci'], v['n'])} |")
    out.append("")

    seeds = [f for f in FOLDS if runs[("baseline", 0, f)] and runs[("baseline", 1, f)]]
    out += ["## 5. Run-to-run noise (baseline seed 0 vs seed 1)", ""]
    if seeds:
        out += ["| Held-out | Translation s0 / s1 (cm) | Rotation s0 / s1 (deg) |", "|---|---|---|"]
        for f in seeds:
            a, b = runs[("baseline", 0, f)]["all"], runs[("baseline", 1, f)]["all"]
            out.append(f"| seq{f:02d} | {a['trans_err_mean_m'] * 100:.2f} / {b['trans_err_mean_m'] * 100:.2f} | "
                       f"{a['rot_err_mean_deg']:.2f} / {b['rot_err_mean_deg']:.2f} |")
    else:
        out.append("Not available yet.")
    out.append("")

    out += ["## 6. Gate", ""]
    fails = [f for f in done if not (base[f]["all"]["trans_err_mean_m"] < avg[str(f)]["all"]["trans_err_mean_m"]
                                     and base[f]["all"]["rot_err_mean_deg"] < avg[str(f)]["all"]["rot_err_mean_deg"])]
    out.append(f"Correlation model: beats the average-motion reference on both measures in {len(done) - len(fails)} of "
               f"{len(done)} finished folds (needs 4 of 5)." + (" The gate can no longer pass." if len(fails) >= 2 else ""))
    out.append("")

    flow = {f: load(f"fold{f:02d}_flow_s0", f) for f in FOLDS}
    fdone = [f for f in FOLDS if flow[f]]
    out += ["## 7. Displacement-field model vs correlation model (seed 0)", "",
            "Added after the correlation model's gate failed (overfitting): the head sees only how far each image region "
            "moved, not what the scene looks like. Same folds, epochs and rules. Chosen after seeing development results, "
            "so these scores are somewhat optimistic; the untouched seq03/seq06 test is the honest measure.", ""]
    if fdone:
        out += ["| Held-out | Translation (cm): flow / corr / avg-motion | Rotation (deg): flow / corr / avg-motion | Raw ATE (m): flow / corr / avg | Scale-aligned ATE (m): flow / corr / avg | Step-size ratio flow | Flow beats avg on both |",
                "|---|---|---|---|---|---|---|"]
        for f in fdone:
            fl, r = flow[f], avg[str(f)]
            c = base[f]
            cv = lambda key, sc=1: f"{c['all'][key] * sc:.2f}" if c else "–"
            ct = lambda key: f"{c['trajectory'][key]:.2f}" if c else "–"
            both = fl["all"]["trans_err_mean_m"] < r["all"]["trans_err_mean_m"] and fl["all"]["rot_err_mean_deg"] < r["all"]["rot_err_mean_deg"]
            out.append(f"| seq{f:02d} | {fl['all']['trans_err_mean_m'] * 100:.2f} / {cv('trans_err_mean_m', 100)} / {r['all']['trans_err_mean_m'] * 100:.2f} | "
                       f"{fl['all']['rot_err_mean_deg']:.2f} / {cv('rot_err_mean_deg')} / {r['all']['rot_err_mean_deg']:.2f} | "
                       f"{fl['trajectory']['ate_raw_rmse_m']:.2f} / {ct('ate_raw_rmse_m')} / {r['trajectory']['ate_raw_rmse_m']:.2f} | "
                       f"{fl['trajectory']['ate_scale_aligned_rmse_m']:.2f} / {ct('ate_scale_aligned_rmse_m')} / {r['trajectory']['ate_scale_aligned_rmse_m']:.2f} | "
                       f"{fl['scale']['gt_step_mean_m'] / fl['scale']['pred_step_mean_m']:.2f} | {'yes' if both else 'no'} |")
        gf = S3 / "gate_flow.json"
        if gf.exists():
            g = json.load(open(gf))
            out.append("")
            out.append(f"Displacement-field gate: {'passed' if g['passed'] else 'failed'} "
                       f"({g['folds_beating_reference']} of {g['folds_evaluated']} folds beat the reference on both measures; needs 4).")
    else:
        out.append("Not available yet (runs start after the correlation model's seq05 run).")
    out.append("")

    if (S3 / "runs" / "fold07_baseline_s0" / "SOURCE.txt").exists():
        out += ["Note: the seq07 seed-0 result is the pilot run, reused because its settings are identical "
                "(`runs/fold07_baseline_s0/SOURCE.txt`).", ""]
    (S3 / "CV_REPORT.md").write_text("\n".join(out))
    print("wrote", S3 / "CV_REPORT.md")


if __name__ == "__main__":
    main()
