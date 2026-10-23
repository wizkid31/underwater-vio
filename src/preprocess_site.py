"""
Preprocess the AQUALOC ARCHAEOLOGICAL-site sequences (the new site) so that
models trained on the harbour can be tested on them.

Run from the project root (venv active):
    python src/preprocess_site.py --list            # just show what it finds, change nothing
    python src/preprocess_site.py                   # process every sequence it finds
    python src/preprocess_site.py --seqs 3 7        # only some

It finds the files by pattern, so exact file names do not matter much.
Expected folder:  data/raw/Archaeo_sites_sequences/
    ..._calibration_files/   (a .yaml with T_cam_imu, intrinsics, timeshift_cam_imu)
    ..._groundtruth_files/   (..._colmap_traj_sequence_NN.txt, "new_" version preferred)
    ..._sequence_N_raw_data.tar.gz   (or already unpacked under extracted/)

For each sequence N it writes, in data/processed/:
    archNN.npz + archNN_frames.npy         images scaled to the SAME focal length as the
                                           harbour images (fair comparison, see below)
    archNNnaive.npz + archNNnaive_frames.npy   images simply squashed to 160x128 (naive)

Why two versions? The new site has a different camera (resolution, lens). A network
trained on harbour images learned "how many pixels = how much motion". Matching the
focal length removes the lens difference, so what is left is the scene/site difference.
Comparing the two versions shows how much the camera change alone costs.

The IMU readings are also rotated into the harbour IMU's orientation (using the
camera-IMU calibration of both rigs), in case the IMU is mounted differently.
"""
import argparse
import re
import tarfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R, Slerp
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "data" / "raw" / "Archaeo_sites_sequences"
HARBOR = ROOT / "data" / "raw" / "Harbor_sites_sequences"
OUT = ROOT / "data" / "processed"
FIG = ROOT / "results" / "preprocess"

IMG_W, IMG_H = 160, 128
STRIDE = 5
IMU_LEN = 50
MAX_KEY_GAP = 20   # new site: ground truth every 20 frames (1 s); fill in between, break at longer gaps
HARBOR_FX_SMALL = 413.32595366566017 / 4.0   # harbour focal length after the 640->160 resize


# ----------------------------------------------------------------------
# Calibration (Kalibr yaml) - parsed with regex, no extra packages needed
# ----------------------------------------------------------------------
def parse_calib(path: Path) -> dict:
    txt = path.read_text()
    out = {"file": path.name}

    def nums(s):
        return [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)]

    m = re.search(r"T_cam_imu:\s*((?:\s*-\s*\[[^\]]*\]\s*){4})", txt)
    if m:
        rows = re.findall(r"\[([^\]]*)\]", m.group(1))
        out["T_cam_imu"] = np.array([nums(r) for r in rows])
    m = re.search(r"intrinsics:\s*\[([^\]]*)\]", txt)
    if m:
        out["intrinsics"] = nums(m.group(1))
    m = re.search(r"resolution:\s*\[([^\]]*)\]", txt)
    if m:
        out["resolution"] = [int(v) for v in nums(m.group(1))]
    m = re.search(r"timeshift_cam_imu:\s*([-+0-9.eE]+)", txt)
    if m:
        out["timeshift"] = float(m.group(1))
    m = re.search(r"distortion_model:\s*(\w+)", txt)
    if m:
        out["distortion_model"] = m.group(1)
    return out


def find_calib(folder: Path):
    for f in sorted(folder.rglob("*.yaml")):
        if "T_cam_imu" in f.read_text():
            return parse_calib(f)
    return None


# ----------------------------------------------------------------------
# Finding the sequences
# ----------------------------------------------------------------------
def seq_number(name: str):
    m = re.search(r"sequence_0*(\d+)", name)
    return int(m.group(1)) if m else None


def find_sequences():
    seqs = {}
    for tgz in sorted(SITE.glob("*raw_data*.tar.gz")):
        n = seq_number(tgz.name)
        if n is not None:
            seqs.setdefault(n, {})["tgz"] = tgz
    for d in sorted((SITE / "extracted").glob("seq*")) if (SITE / "extracted").exists() else []:
        m = re.match(r"seq0*(\d+)$", d.name)
        if m:
            seqs.setdefault(int(m.group(1)), {})["dir"] = d
    gt_files = sorted(SITE.rglob("*traj*sequence*.txt"))
    for n in seqs:
        cands = [f for f in gt_files if seq_number(f.name) == n]
        new = [f for f in cands if f.name.startswith("new_")]
        seqs[n]["gt"] = (new or cands or [None])[0]
    return dict(sorted(seqs.items()))


def ensure_extracted(n, info):
    base = SITE / "extracted" / f"seq{n:02d}"
    if base.exists() and any(base.rglob("*.csv")):
        return base
    if "tgz" not in info:
        raise FileNotFoundError(f"sequence {n}: no raw_data .tar.gz and nothing unpacked")
    print(f"  unpacking {info['tgz'].name} (a few minutes)...")
    base.mkdir(parents=True, exist_ok=True)
    with tarfile.open(info["tgz"]) as tf:
        tf.extractall(base, filter="data")
    return base


def find_one(base: Path, pattern: str):
    hits = sorted(base.rglob(pattern))
    if not hits:
        raise FileNotFoundError(f"no file matching {pattern} under {base}")
    return hits[0]


def load_sequence(n, info):
    base = ensure_extracted(n, info)
    imu = pd.read_csv(find_one(base, "*imu*.csv"))
    imu = imu.iloc[:, :7]
    imu.columns = ["t_ns", "wx", "wy", "wz", "ax", "ay", "az"]

    img = pd.read_csv(find_one(base, "*img*.csv"))
    img = img.iloc[:, :2]
    img.columns = ["t_ns", "frame"]
    img["frame"] = img["frame"].astype(str).str.strip()

    dep = pd.read_csv(find_one(base, "*depth*.csv")).iloc[:, :2]
    dep.columns = ["t_ns", "depth"]
    n0 = len(dep)
    dep = dep[(dep.depth > 0) & (dep.depth < 2000)]
    med = dep.depth.rolling(9, center=True, min_periods=1).median()
    dep = dep[(dep.depth - med).abs() < 0.5].reset_index(drop=True)

    png = find_one(base, "*.png")
    img_dir = png.parent

    if info.get("gt") is None:
        raise FileNotFoundError(f"sequence {n}: no ground-truth trajectory file found")
    gt = pd.read_csv(info["gt"], sep=r"\s+", header=None,
                     names=["idx", "tx", "ty", "tz", "qx", "qy", "qz", "qw"], comment="#")
    gt["idx"] = gt["idx"].round().astype(int)
    gt = gt[gt.idx < len(img)].sort_values("idx").reset_index(drop=True)
    return imu, img, dep, gt, img_dir, n0 - len(dep)


# ----------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------
def to_small(im, mode, fx):
    if mode == "naive":
        return cv2.resize(im, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    # "focal": scale so the focal length matches the harbour images, then centre crop / pad
    s = HARBOR_FX_SMALL / fx
    h, w = im.shape
    small = cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.full((IMG_H, IMG_W), int(np.median(small)), np.uint8)
    sh, sw = small.shape
    y0, x0 = (sh - IMG_H) // 2, (sw - IMG_W) // 2
    sy0, sx0 = max(0, y0), max(0, x0)
    dy0, dx0 = max(0, -y0), max(0, -x0)
    hh, ww = min(IMG_H - dy0, sh - sy0), min(IMG_W - dx0, sw - sx0)
    out[dy0:dy0 + hh, dx0:dx0 + ww] = small[sy0:sy0 + hh, sx0:sx0 + ww]
    return out


def load_frames(img_dir, names, fx):
    focal = np.empty((len(names), IMG_H, IMG_W), np.uint8)
    naive = np.empty((len(names), IMG_H, IMG_W), np.uint8)
    for k, name in enumerate(tqdm(names, desc="  frames", leave=False)):
        im = cv2.imread(str(img_dir / name), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(img_dir / name)
        focal[k] = to_small(im, "focal", fx)
        naive[k] = to_small(im, "naive", fx)
    return focal, naive


# ----------------------------------------------------------------------
# One sequence
# ----------------------------------------------------------------------
def process(n, info, site_cal, imu_rot):
    print(f"\n=== Archaeological sequence {n} ===")
    imu, img, dep, gt, img_dir, n_bad = load_sequence(n, info)
    shift = site_cal.get("timeshift", 0.0)
    fx = site_cal["intrinsics"][0]

    t0 = int(img.t_ns.iloc[0])
    t_img = (img.t_ns.values.astype(np.int64) - t0) / 1e9
    t_imu = (imu.t_ns.values.astype(np.int64) - t0) / 1e9 - shift
    t_dep = (dep.t_ns.values.astype(np.int64) - t0) / 1e9
    imu_v = imu[["wx", "wy", "wz", "ax", "ay", "az"]].values.astype(np.float64)
    imu_v[:, :3] = imu_v[:, :3] @ imu_rot.T          # gyro into harbour-IMU orientation
    imu_v[:, 3:] = imu_v[:, 3:] @ imu_rot.T          # accel too

    hz_img = 1 / np.median(np.diff(t_img))
    hz_imu = 1 / np.median(np.diff(t_imu))
    print(f"  images {len(img)} (~{hz_img:.1f} Hz) | IMU ~{hz_imu:.0f} Hz | depth {dep.depth.min():.1f}"
          f"-{dep.depth.max():.1f} m ({n_bad} bad readings removed) | GT poses {len(gt)} ({info['gt'].name})")

    focal_arr, naive_arr = load_frames(img_dir, img.frame.tolist(), fx)

    # Ground truth for every frame, only inside segments without long gaps.
    # The new site has ground truth only every 20 frames (1 s): poses in between are
    # interpolated for the model INPUT pairs, but evaluation uses only the real poses.
    key = gt.idx.values
    frames = np.arange(key[0], key[-1] + 1)
    pos = np.stack([np.interp(frames, key, gt[c].values) for c in ["tx", "ty", "tz"]], axis=1)
    rot = Slerp(key, R.from_quat(gt[["qx", "qy", "qz", "qw"]].values))(frames)
    steps = np.diff(key)
    seg_of_key = np.r_[0, np.cumsum(steps > MAX_KEY_GAP)]
    j = np.searchsorted(key, frames, side="right") - 1
    nxt = np.minimum(j + 1, len(key) - 1)
    valid = (key[j] == frames) | ((key[nxt] - key[j]) <= MAX_KEY_GAP)
    seg_f = seg_of_key[j]
    gaps = steps[steps > MAX_KEY_GAP]
    print(f"  GT steps seen: {np.unique(steps)[:8]} | GT every {int(np.median(steps))} frames | "
          f"gaps longer than {MAX_KEY_GAP}: {len(gaps)} | segments: {seg_of_key[-1] + 1}")

    a = np.arange(len(frames) - STRIDE)
    b = a + STRIDE
    ok = valid[a] & valid[b] & (seg_f[a] == seg_f[b])
    a, b = a[ok], b[ok]
    i0, i1, seg = frames[a], frames[b], seg_f[a]
    r0, r1 = rot[a], rot[b]
    d_pos = r0.inv().apply(pos[b] - pos[a])
    d_rot = (r0.inv() * r1).as_rotvec()
    target = np.hstack([d_pos, d_rot]).astype(np.float32)

    imu_win = np.empty((len(i0), IMU_LEN, 6), np.float32)
    for k, (fa, fb) in enumerate(zip(i0, i1)):
        tq = np.linspace(t_img[fa], t_img[fb], IMU_LEN)
        imu_win[k] = np.stack([np.interp(tq, t_imu, imu_v[:, c]) for c in range(6)], axis=1)
    depth0 = np.interp(t_img[i0], t_dep, dep.depth.values).astype(np.float32)
    depth1 = np.interp(t_img[i1], t_dep, dep.depth.values).astype(np.float32)
    key_set = set(key.tolist())
    is_key = np.array([(fa in key_set) and (fb in key_set) for fa, fb in zip(i0, i1)])

    # Label self-check (same as harbour)
    pair_at = {int(f): k for k, f in enumerate(i0)}
    f0, err = frames[0], 0.0
    for s_id in np.unique(seg):
        start = int(i0[seg == s_id].min())
        p, r, f = pos[start - f0].copy(), rot[start - f0], start
        while f in pair_at and seg[pair_at[f]] == s_id:
            k = pair_at[f]
            p = p + r.apply(d_pos[k]); r = r * R.from_rotvec(d_rot[k]); f = int(i1[k])
            err = max(err, float(np.linalg.norm(p - pos[f - f0])))

    OUT.mkdir(parents=True, exist_ok=True)
    common = dict(i0=i0, i1=i1, is_key=is_key, seg=seg, imu=imu_win, depth0=depth0,
                  ddepth=(depth1 - depth0), dt=(t_img[i1] - t_img[i0]).astype(np.float32),
                  target=target, gt_frames=frames, gt_pos=pos, gt_quat=rot.as_quat(), t_img=t_img,
                  gt_keys=key)
    for name, arr in [(f"arch{n:02d}", focal_arr), (f"arch{n:02d}naive", naive_arr)]:
        np.save(OUT / f"{name}_frames.npy", arr)
        np.savez_compressed(OUT / f"{name}.npz", **common)

    # Picture: one frame, harbour-style focal version vs naive
    FIG.mkdir(parents=True, exist_ok=True)
    k = len(img) // 2
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].imshow(cv2.imread(str(img_dir / img.frame.iloc[k]), cv2.IMREAD_GRAYSCALE), cmap="gray")
    ax[0].set_title("original")
    ax[1].imshow(focal_arr[k], cmap="gray"); ax[1].set_title("focal-matched (used for the fair test)")
    ax[2].imshow(naive_arr[k], cmap="gray"); ax[2].set_title("naive squash")
    for x in ax:
        x.axis("off")
    fig.tight_layout(); fig.savefig(FIG / f"arch{n:02d}_frames.png", dpi=100); plt.close(fig)

    move = np.linalg.norm(d_pos, axis=1) * 100
    turn = np.degrees(np.linalg.norm(d_rot, axis=1))
    print(f"  pairs {len(i0)} | real-GT poses {len(key)} | move per pair mean {move.mean():.1f} cm | "
          f"turn per pair mean {turn.mean():.2f} deg")
    print(f"  LABEL CHECK max error: {err:.2e} m  (should be ~0)")
    return dict(seq=f"arch{n:02d}", images=len(img), pairs=len(i0), gt_poses=len(key),
                duration_s=round(float(t_img[-1]), 1), move_cm=round(float(move.mean()), 2),
                turn_deg=round(float(turn.mean()), 2), depth_m=round(float(dep.depth.median()), 1),
                label_err=err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="*", type=int, help="sequence numbers (default: all found)")
    ap.add_argument("--list", action="store_true", help="only show what was found")
    args = ap.parse_args()

    if not SITE.exists():
        raise SystemExit(f"Folder not found: {SITE}")
    site_cal = find_calib(SITE)
    harbor_cal = find_calib(HARBOR)
    seqs = find_sequences()

    print("Calibration (new site):", {k: (v if k != "T_cam_imu" else "4x4 found")
                                      for k, v in (site_cal or {}).items()})
    print("Calibration (harbour) :", {k: (v if k != "T_cam_imu" else "4x4 found")
                                      for k, v in (harbor_cal or {}).items()})
    print("Sequences found:")
    for n, info in seqs.items():
        print(f"  {n:2d}: archive={'tgz' in info}, unpacked={'dir' in info}, "
              f"GT={info['gt'].name if info.get('gt') else None}")

    if site_cal is None or "intrinsics" not in site_cal:
        raise SystemExit("Could not find the new-site calibration yaml (with T_cam_imu and intrinsics).")
    imu_rot = np.eye(3)
    if harbor_cal is not None and "T_cam_imu" in harbor_cal and "T_cam_imu" in site_cal:
        R_ch = harbor_cal["T_cam_imu"][:3, :3]
        R_cs = site_cal["T_cam_imu"][:3, :3]
        imu_rot = R_ch.T @ R_cs
        ang = np.degrees(R.from_matrix(imu_rot).magnitude())
        print(f"IMU mounting difference between the two rigs: {ang:.1f} deg "
              f"({'rotating new-site IMU into harbour orientation' if ang > 1 else 'negligible'})")
    print(f"Focal length: new site fx={site_cal['intrinsics'][0]:.1f} px at {site_cal.get('resolution')} "
          f"-> scale {HARBOR_FX_SMALL / site_cal['intrinsics'][0]:.3f} to match harbour")
    if args.list:
        return

    todo = args.seqs or list(seqs)
    rows = [process(n, seqs[n], site_cal, imu_rot) for n in todo]
    table = pd.DataFrame(rows)
    print("\n================ SUMMARY (new site) ================")
    print(table.to_string(index=False))
    table.to_csv(OUT / "summary_arch.csv", index=False)
    print("\nEvaluate with e.g.:  python src/evaluate.py --run imu_final_s0 --seqs "
          + " ".join(table.seq) + " " + " ".join(s + "naive" for s in table.seq))


if __name__ == "__main__":
    main()