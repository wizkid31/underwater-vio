"""Visual-inertial error-state EKF for the AQUALOC Harbor robot (no COLMAP, no CNN-LSTM).

Sensors: IMU (gyroscope + accelerometer, about 197 Hz) for prediction; pressure depth
(about 5-10 Hz); classical two-view geometry between keyframes (ekf/vision.py) for the gyro
bias and the direction of travel. Magnetometer heading is implemented but switched off
(use_mag, see SETTINGS). One camera gives no distance, so variant "vio_speed" adds a
typical-speed prior on |v|; "vio_free" has none (and runs off).

State: position p and velocity v in the world frame W (z up, gravity -g e_z), attitude R_WB
(body = IMU frame), gyro bias bg, accelerometer bias ba. Error state (15): dp, dv, dtheta
(world-frame attitude error, R = Exp(dtheta) R_hat), dbg, dba.

Every fixed setting is decided from the calibration files or the development sequences
(seq01/02/04/05/07), never from seq03/seq06; see SETTINGS. COLMAP poses are not used here.
"""
import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Harbor_sites_sequences"
CALIB = RAW / "harbor_calibration_files"

NOISE = yaml.safe_load(open(CALIB / "harbor_imu_noises.yaml"))["imu0"]
CAM = yaml.safe_load(open(CALIB / "harbor_imu_camera_calib.yaml"))["cam0"]
T_IMU_CAM = np.array(CAM["T_imu_cam"])          # camera -> IMU (Kalibr convention)
TIMESHIFT = float(CAM["timeshift_cam_imu"])     # t_imu = t_cam + shift

SETTINGS = dict(
    # From harbor_imu_noises.yaml, inflated for a real vehicle (thrusters, vibration).
    acc_noise=NOISE["accelerometer_noise_density"] * 5, gyro_noise=NOISE["gyroscope_noise_density"] * 5,
    acc_walk=NOISE["accelerometer_random_walk"] * 10, gyro_walk=NOISE["gyroscope_random_walk"] * 10,
    # Development sequences: median |accelerometer| 9.65-9.68 m/s^2 (sensor reads ~1.5% low).
    gravity=9.669,
    # Magnetometer hard-iron offset (uT), sphere fit on development data; residual spread about +-15%.
    # use_mag=False: in a check on the development sequences the magnetometer made rotation worse
    # (per-step error 0.90 deg with it vs 0.25 deg without), because the harbour's metal distorts
    # the field. Decided before running seq03/seq06.
    use_mag=False,
    mag_offset=np.array([0.2, 4.2, 22.9]), mag_sigma_deg=15.0, mag_gate_deg=45.0, mag_rate_hz=5.0,
    # Pressure: stage-1 fit residual 2-5 cm.
    depth_sigma=0.05,
    speed_rate_hz=4.0,
    init_seconds=1.0,
    # Visual-inertial variants (images via ekf/vision.py; no COLMAP, no CNN). From seq07 checks:
    # direction of travel median error 7 deg (with outliers, hence a chi-square gate); rotation
    # median 0.56 deg per 0.25 s step, used only to estimate the gyro bias.
    vis_dir_sigma_deg=10.0, vis_rot_sigma_deg=0.6, vis_gate_chi2=11.34, vis_min_speed=0.02,
    vis_min_flow_px=6.0,
    # Typical-speed prior for the scale (variant vio_speed). Chosen on the development sequences:
    # 0.17 +- 0.10 m/s (median moving speed) made paths 16-43% too long because the robot also
    # hovers; 0.12 +- 0.05 gave the lowest development errors (mean end-point 6.4 vs 10.7 m).
    speed_mean=0.12, speed_mag_sigma=0.05,
)


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def load(seq):
    d = RAW / "extracted" / f"seq{seq:02d}" / "raw_data"
    imu = pd.read_csv(d / f"harbor_imu_sequence_{seq:02d}.csv").to_numpy()
    mag = pd.read_csv(d / f"harbor_mag_sequence_{seq:02d}.csv").to_numpy()
    dep = pd.read_csv(d / f"harbor_depth_sequence_{seq:02d}.csv").to_numpy()
    img = pd.read_csv(d / f"harbor_img_sequence_{seq:02d}.csv")
    # Depth cleaning: out-of-range readings and short spikes (stage 1 found 0-3 per sequence).
    dep = dep[np.isfinite(dep[:, 1]) & (dep[:, 1] > 0) & (dep[:, 1] < 20)]
    med = pd.Series(dep[:, 1]).rolling(5, center=True, min_periods=1).median().to_numpy()
    dep = dep[np.abs(dep[:, 1] - med) < 0.3]
    frames = img.iloc[:, 1].str.extract(r"(\d+)")[0].astype(int).to_numpy()
    img_t = img.iloc[:, 0].to_numpy().astype(np.int64)
    return dict(t=imu[:, 0].astype(np.int64), w=imu[:, 1:4], a=imu[:, 4:7],
                mag_t=mag[:, 0].astype(np.int64), mag=mag[:, 1:4] * 1e6,
                dep_t=dep[:, 0].astype(np.int64), dep=dep[:, 1],
                frame_t=dict(zip(frames, img_t + int(TIMESHIFT * 1e9))))   # in IMU clock


def heading(R, m_b):
    m = R @ m_b
    return np.arctan2(m[1], m[0])


def run(seq, variant="vio_speed", S=SETTINGS):
    if variant not in ("vio_speed", "vio_free"):
        raise ValueError(f"unknown variant {variant}")
    D = load(seq)
    t, w, a = D["t"], D["w"], D["a"]
    g = np.array([0, 0, -S["gravity"]])
    # Initial attitude: gravity direction from the mean specific force over the first second
    # (the robot is already moving, so this is approximate); world yaw = arbitrary (0).
    t0 = t[0]
    first = t < t0 + S["init_seconds"] * 1e9
    up_b = a[first].mean(0); up_b /= np.linalg.norm(up_b)
    R = Rot.align_vectors([[0, 0, 1]], [up_b])[0].as_matrix()
    m_first = (D["mag"][D["mag_t"] < t0 + S["init_seconds"] * 1e9] - S["mag_offset"]).mean(0)
    psi_ref = heading(R, m_first)
    p, v, bg, ba = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    P = np.diag([0] * 3 + [0.2 ** 2] * 3 + [np.radians(3) ** 2] * 2 + [np.radians(5) ** 2]
                + [0.02 ** 2] * 3 + [0.15 ** 2] * 3)
    depth0 = D["dep"][0]

    def update(H, r, Rn, gate=None):
        nonlocal p, v, R, bg, ba, P
        S_ = H @ P @ H.T + Rn
        Si = np.linalg.inv(S_)
        if gate is not None and r @ Si @ r > gate:
            return False
        K = P @ H.T @ Si
        dx = K @ r
        p, v = p + dx[0:3], v + dx[3:6]
        R = Rot.from_rotvec(dx[6:9]).as_matrix() @ R
        bg, ba = bg + dx[9:12], ba + dx[12:15]
        I_KH = np.eye(15) - K @ H
        P = I_KH @ P @ I_KH.T + K @ Rn @ K.T
        return True

    # Visual measurements: one event per image pair, applied when
    # the IMU clock reaches frame b. Needs the attitude at frame a, recorded on the way.
    R_bc = T_IMU_CAM[:3, :3]
    R_at = {}
    V = pd.read_csv(ROOT / "data" / "processed" / "harbor" / "ekf" / f"vision_seq{seq:02d}.csv")
    V = V[V.ok & V.frame_a.isin(D["frame_t"].keys()) & V.frame_b.isin(D["frame_t"].keys())]
    vis = sorted((D["frame_t"][r.frame_b], D["frame_t"][r.frame_a], r) for r in V.itertuples())
    key_t = sorted(D["frame_t"][f] for f in D["frame_t"] if f % 5 == 0)
    gyro_cum = np.vstack([np.zeros(3), np.cumsum(w[:-1] * (np.diff(t)[:, None] / 1e9), 0)])
    vi, ki = 0, 0
    stats = dict(dir_used=0, dir_gated=0, bias_used=0, bias_gated=0)

    di, mi = 0, 0
    next_mag, next_speed = t0, t0
    out_t, out_R, out_p, out_sd = [], [], [], []
    for k in range(len(t) - 1):
        dt = (t[k + 1] - t[k]) / 1e9
        wk, fk = w[k] - bg, a[k] - ba
        aW = R @ fk + g
        p = p + v * dt + 0.5 * aW * dt * dt
        v = v + aW * dt
        R = R @ Rot.from_rotvec(wk * dt).as_matrix()
        F = np.eye(15)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -skew(R @ fk) * dt
        F[3:6, 12:15] = -R * dt
        F[6:9, 9:12] = -R * dt
        Q = np.zeros((15, 15))
        Q[3:6, 3:6] = np.eye(3) * S["acc_noise"] ** 2 * dt
        Q[6:9, 6:9] = np.eye(3) * S["gyro_noise"] ** 2 * dt
        Q[9:12, 9:12] = np.eye(3) * S["gyro_walk"] ** 2 * dt
        Q[12:15, 12:15] = np.eye(3) * S["acc_walk"] ** 2 * dt
        P = F @ P @ F.T + Q
        tk = t[k + 1]
        # Pressure: world z (up) = -(depth - depth0). Lever arm sensor-to-IMU unknown, ignored.
        while di < len(D["dep_t"]) and D["dep_t"][di] <= tk:
            H = np.zeros((1, 15)); H[0, 2] = 1
            update(H, np.array([-(D["dep"][di] - depth0) - p[2]]), np.array([[S["depth_sigma"] ** 2]]))
            di += 1
        # Magnetometer heading at mag_rate_hz, with gating.
        if S["use_mag"] and tk >= next_mag:
            next_mag = tk + 1e9 / S["mag_rate_hz"]
            while mi < len(D["mag_t"]) - 1 and D["mag_t"][mi] < tk:
                mi += 1
            r = (psi_ref - heading(R, D["mag"][mi] - S["mag_offset"]) + np.pi) % (2 * np.pi) - np.pi
            if abs(r) < np.radians(S["mag_gate_deg"]):
                H = np.zeros((1, 15)); H[0, 8] = 1
                update(H, np.array([r]), np.array([[np.radians(S["mag_sigma_deg"]) ** 2]]))
        # Typical-speed prior on |v| (scale for the camera's direction-only information).
        if variant == "vio_speed" and tk >= next_speed:
            next_speed = tk + 1e9 / S["speed_rate_hz"]
            sp = np.linalg.norm(v)
            if sp > 1e-3:
                H = np.zeros((1, 15)); H[0, 3:6] = v / sp
                update(H, np.array([S["speed_mean"] - sp]), np.array([[S["speed_mag_sigma"] ** 2]]))
        while ki < len(key_t) and key_t[ki] <= tk:
            R_at[key_t[ki]] = R.copy(); ki += 1
        while vi < len(vis) and vis[vi][0] <= tk:
            tb, ta, r = vis[vi]; vi += 1
            if ta not in R_at:
                continue
            ia, ib = np.searchsorted(t, [ta, tb])
            dtv = (t[ib] - t[ia]) / 1e9
            if dtv <= 0:
                continue
            # (a) Gyro bias: mean gyro over the pair minus the image rotation rate (body frame).
            w_vis = R_bc @ np.array([r.rx, r.ry, r.rz]) / dtv
            H = np.zeros((3, 15)); H[:, 9:12] = np.eye(3)
            z = (gyro_cum[ib] - gyro_cum[ia]) / dtv - w_vis
            ok = update(H, z - bg, np.eye(3) * (np.radians(S["vis_rot_sigma_deg"]) / dtv) ** 2, S["vis_gate_chi2"])
            stats["bias_used" if ok else "bias_gated"] += 1
            # (b) Direction of travel: unit displacement (camera frame a) vs unit velocity (world).
            sp = np.linalg.norm(v)
            if sp < S["vis_min_speed"] or r.flow_px < S["vis_min_flow_px"]:
                continue
            d_w = R_at[ta] @ R_bc @ np.array([r.dx, r.dy, r.dz])
            u = v / sp
            H = np.zeros((3, 15)); H[:, 3:6] = (np.eye(3) - np.outer(u, u)) / sp
            ok = update(H, d_w - u, np.eye(3) * np.radians(S["vis_dir_sigma_deg"]) ** 2, S["vis_gate_chi2"])
            stats["dir_used" if ok else "dir_gated"] += 1
        out_t.append(tk); out_R.append(R.copy()); out_p.append(p.copy())
        out_sd.append(np.sqrt(np.diag(P)[[0, 1, 2, 8]]))
    return dict(t=np.array(out_t), R=np.array(out_R), p=np.array(out_p), sd=np.array(out_sd),
                frame_t=D["frame_t"], bg=bg, ba=ba, stats=stats)


def camera_poses(res, frames):
    """Camera poses (R_WC, p_WC) at the given image frame numbers (nearest IMU sample)."""
    tq = np.array([res["frame_t"][f] for f in frames])
    idx = np.clip(np.searchsorted(res["t"], tq), 0, len(res["t"]) - 1)
    R_bc, t_bc = T_IMU_CAM[:3, :3], T_IMU_CAM[:3, 3]
    Rw = res["R"][idx]
    return Rw @ R_bc, res["p"][idx] + Rw @ t_bc
