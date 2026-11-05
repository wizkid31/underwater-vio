"""Error-state EKF for the AQUALOC Harbor robot from its own sensors only (no camera, no COLMAP).

Sensors: IMU (gyroscope + accelerometer, about 197 Hz) for prediction; pressure depth
(about 5-10 Hz) as a measurement. Magnetometer heading is implemented but switched off
(use_mag, see SETTINGS). Variant "speed_prior" adds a
weak zero-velocity pseudo-measurement at 4 Hz, which encodes "the robot moves slowly"
(development sequences: median about 0.15-0.2 m/s).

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
    # use_mag=False: on the development sequences the magnetometer made rotation worse (per-step
    # error 0.90 deg with it vs 0.25 deg without; heading at the end 108 vs 74 deg), because the
    # harbour's metal distorts the field. Decided before running seq03/seq06.
    use_mag=False,
    mag_offset=np.array([0.2, 4.2, 22.9]), mag_sigma_deg=15.0, mag_gate_deg=45.0, mag_rate_hz=5.0,
    # Pressure: stage-1 fit residual 2-5 cm.
    depth_sigma=0.05,
    # Weak "moves slowly" prior (variant speed_prior only).
    speed_sigma=0.25, speed_rate_hz=4.0,
    init_seconds=1.0,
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


def run(seq, variant="speed_prior", S=SETTINGS):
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

    def update(H, r, Rn):
        nonlocal p, v, R, bg, ba, P
        S_ = H @ P @ H.T + Rn
        K = P @ H.T @ np.linalg.inv(S_)
        dx = K @ r
        p, v = p + dx[0:3], v + dx[3:6]
        R = Rot.from_rotvec(dx[6:9]).as_matrix() @ R
        bg, ba = bg + dx[9:12], ba + dx[12:15]
        I_KH = np.eye(15) - K @ H
        P = I_KH @ P @ I_KH.T + K @ Rn @ K.T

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
        if variant == "speed_prior" and tk >= next_speed:
            next_speed = tk + 1e9 / S["speed_rate_hz"]
            H = np.zeros((3, 15)); H[:, 3:6] = np.eye(3)
            update(H, -v, np.eye(3) * S["speed_sigma"] ** 2)
        out_t.append(tk); out_R.append(R.copy()); out_p.append(p.copy())
        out_sd.append(np.sqrt(np.diag(P)[[0, 1, 2, 8]]))
    return dict(t=np.array(out_t), R=np.array(out_R), p=np.array(out_p), sd=np.array(out_sd),
                frame_t=D["frame_t"], bg=bg, ba=ba)


def camera_poses(res, frames):
    """Camera poses (R_WC, p_WC) at the given image frame numbers (nearest IMU sample)."""
    tq = np.array([res["frame_t"][f] for f in frames])
    idx = np.clip(np.searchsorted(res["t"], tq), 0, len(res["t"]) - 1)
    R_bc, t_bc = T_IMU_CAM[:3, :3], T_IMU_CAM[:3, 3]
    Rw = res["R"][idx]
    return Rw @ R_bc, res["p"][idx] + Rw @ t_bc
