"""Prediction and metrics for a held-out sequence (stage 3).

Prediction rule (DESIGN_CHECK.md section 6): every step takes the prediction from the
window in which it sits latest. Metrics (all on valid labelled steps):
  per step     translation error (m), rotation error (deg), direction error (deg)
  scale        s minimising |s * t_pred - t_gt|^2 (s > 1: predictions too small), with a
               block-bootstrap 95% CI; translation error after applying s
  trajectory   per segment, relative motions chained from identity; RMSE after a rigid
               alignment (raw, scale kept) and after a similarity alignment (scale fitted)
  flags        steps grouped clean / low-texture only / glare only / both (either frame)
Confidence intervals use a block bootstrap over consecutive steps (blocks of 20).
"""
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

from data import STAGE2, TARGETS, eval_windows

BLOCK = 20
N_BOOT = 1000


@torch.no_grad()
def predict_sequence(model, seq, images, targets, mean, std, device, batch=8):
    model.eval()
    best = {}  # frame_a -> (position, prediction)
    wins = eval_windows(seq)
    for L in sorted({len(w) for w in wins}):
        group = [w for w in wins if len(w) == L]
        for i in range(0, len(group), batch):
            chunk = group[i:i + batch]
            x = torch.from_numpy(np.stack([np.stack([images[(seq, f)] for f in w]) for w in chunk]))
            x = x.to(device).float().unsqueeze(2) / 255.0
            pred = model(x).cpu().numpy() * std + mean
            for w, p in zip(chunk, pred):
                for pos, a in enumerate(w[:-1]):
                    if a not in best or pos > best[a][0]:
                        best[a] = (pos, p[pos])
    rows = []
    for a in sorted(best):
        rows.append(dict(seq=seq, frame_a=a, frame_b=a + 5, position=best[a][0],
                         **{f"pred_{k}": v for k, v in zip(TARGETS, best[a][1])},
                         **{f"gt_{k}": v for k, v in zip(TARGETS, targets[(seq, a)])}))
    return pd.DataFrame(rows)


def _block_boot(n, stat, rng):
    starts = np.arange(0, n, BLOCK)
    vals = []
    for _ in range(N_BOOT):
        pick = rng.choice(starts, len(starts))
        idx = np.concatenate([np.arange(s, min(s + BLOCK, n)) for s in pick])
        v = stat(idx)
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [np.nan, np.nan]


def _umeyama(src, dst, with_scale):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / xs.var(0).sum() if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def _chain(t, rv):
    T = np.eye(4)
    pos = [T[:3, 3].copy()]
    Rm = Rotation.from_rotvec(rv).as_matrix()
    for k in range(len(t)):
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = Rm[k], t[k]
        T = T @ step
        pos.append(T[:3, 3].copy())
    return np.array(pos)


def metrics(df, seed=0):
    rng = np.random.default_rng(seed)
    flags = pd.read_csv(STAGE2 / "flags.csv").set_index(["seq", "frame"])
    df = df.sort_values("frame_a").reset_index(drop=True)
    tp = df[[f"pred_{k}" for k in TARGETS[:3]]].to_numpy()
    tg = df[[f"gt_{k}" for k in TARGETS[:3]]].to_numpy()
    rp = df[[f"pred_{k}" for k in TARGETS[3:]]].to_numpy()
    rg = df[[f"gt_{k}" for k in TARGETS[3:]]].to_numpy()

    df["trans_err_m"] = np.linalg.norm(tp - tg, axis=1)
    df["rot_err_deg"] = np.degrees((Rotation.from_rotvec(rp).inv() * Rotation.from_rotvec(rg)).magnitude())
    ok = (np.linalg.norm(tp, axis=1) > 0.01) & (np.linalg.norm(tg, axis=1) > 0.01)
    cos = (tp * tg).sum(1) / (np.linalg.norm(tp, axis=1) * np.linalg.norm(tg, axis=1) + 1e-12)
    df["dir_err_deg"] = np.where(ok, np.degrees(np.arccos(np.clip(cos, -1, 1))), np.nan)

    scale = lambda i: (tp[i] * tg[i]).sum() / (tp[i] ** 2).sum()
    s = float(scale(np.arange(len(df))))
    df["trans_err_scaled_m"] = np.linalg.norm(s * tp - tg, axis=1)

    seq = int(df.seq.iloc[0])
    lt = np.array([flags.loc[(seq, a), "low_texture"] or flags.loc[(seq, b), "low_texture"] for a, b in zip(df.frame_a, df.frame_b)])
    gl = np.array([flags.loc[(seq, a), "glare"] or flags.loc[(seq, b), "glare"] for a, b in zip(df.frame_a, df.frame_b)])
    df["flag_group"] = np.select([lt & gl, lt, gl], ["both", "low_texture_only", "glare_only"], "clean")

    def summary(sub_idx):
        sub = df.iloc[sub_idx]
        n = len(sub)
        if n == 0:
            return dict(n=0)
        te, re_ = sub.trans_err_m.to_numpy(), sub.rot_err_deg.to_numpy()
        return dict(n=n, trans_err_mean_m=float(te.mean()), trans_err_mean_ci=_block_boot(n, lambda i: te[i].mean(), rng),
                    trans_err_median_m=float(np.median(te)),
                    rot_err_mean_deg=float(re_.mean()), rot_err_mean_ci=_block_boot(n, lambda i: re_[i].mean(), rng),
                    rot_err_median_deg=float(np.median(re_)),
                    dir_err_median_deg=float(np.nanmedian(sub.dir_err_deg)) if sub.dir_err_deg.notna().any() else None)

    # Trajectories: one per contiguous run of steps (segments; gaps break the chain).
    seg_id = np.concatenate([[0], np.cumsum(np.diff(df.frame_a.to_numpy()) != 5)])
    traj = []
    for g in np.unique(seg_id):
        i = np.where(seg_id == g)[0]
        if len(i) < 2:
            continue
        P, G = _chain(tp[i], rp[i]), _chain(tg[i], rg[i])
        s_r, R_r, t_r = _umeyama(P, G, False)
        s_s, R_s, t_s = _umeyama(P, G, True)
        traj.append(dict(first_frame=int(df.frame_a.iloc[i[0]]), steps=len(i),
                         gt_path_m=float(np.linalg.norm(np.diff(G, axis=0), axis=1).sum()),
                         ate_raw_rmse_m=float(np.sqrt(((P @ R_r.T + t_r - G) ** 2).sum(1).mean())),
                         ate_scale_aligned_rmse_m=float(np.sqrt(((s_s * P @ R_s.T + t_s - G) ** 2).sum(1).mean())),
                         sim3_scale=float(s_s)))
    tr = pd.DataFrame(traj)
    w = tr.steps / tr.steps.sum()
    out = dict(
        seq=seq, n_steps=len(df),
        all=summary(np.arange(len(df))),
        scale=dict(s=s, ci95=_block_boot(len(df), scale, rng),
                   trans_err_mean_before_m=float(df.trans_err_m.mean()),
                   trans_err_mean_after_m=float(df.trans_err_scaled_m.mean()),
                   gt_step_mean_m=float(np.linalg.norm(tg, axis=1).mean()),
                   pred_step_mean_m=float(np.linalg.norm(tp, axis=1).mean())),
        trajectory=dict(ate_raw_rmse_m=float(np.sqrt((w * tr.ate_raw_rmse_m ** 2).sum())),
                        ate_scale_aligned_rmse_m=float(np.sqrt((w * tr.ate_scale_aligned_rmse_m ** 2).sum())),
                        segments=tr.to_dict("records")),
        flag_groups={g: summary(np.where(df.flag_group == g)[0]) for g in ("clean", "low_texture_only", "glare_only", "both")},
    )
    return out, df
