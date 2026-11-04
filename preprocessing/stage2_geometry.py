"""Stage 2: deterministic geometric preprocessing (lens correction + resize).

Pipeline per image: fisheye (equidistant) undistortion at full resolution with
balance=0 (crop to valid pixels), bilinear remap, then area resize to 320x256.
No contrast enhancement and no augmentation; those stay out of the stored images.

The intrinsics of the stored images are K_out (pinhole, zero distortion). Resizing
by s maps pixel centres as u' = (u + 0.5) * s - 0.5.
"""
import json

import cv2
import numpy as np

import harbor_io as io
import stage2_config as cfg


def build():
    calib = io.load_calib()
    K, D = calib["K"], calib["D"]
    if calib["model"] != "equidistant":
        raise ValueError(f"unexpected distortion model {calib['model']}")
    w, h = calib["resolution"]
    K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=cfg.UNDISTORT_BALANCE)
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K_new, (w, h), cv2.CV_16SC2)
    ow, oh = cfg.OUTPUT_SIZE
    sx, sy = ow / w, oh / h
    K_out = np.array([[K_new[0, 0] * sx, 0, (K_new[0, 2] + 0.5) * sx - 0.5],
                      [0, K_new[1, 1] * sy, (K_new[1, 2] + 0.5) * sy - 0.5],
                      [0, 0, 1.0]])
    return dict(K=K, D=D, K_new=K_new, K_out=K_out, map1=map1, map2=map2, size_in=(w, h))


def apply(img, geo):
    if img.shape[::-1] != geo["size_in"]:
        raise ValueError(f"image size {img.shape[::-1]} does not match calibration {geo['size_in']}")
    und = cv2.remap(img, geo["map1"], geo["map2"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.resize(und, cfg.OUTPUT_SIZE, interpolation=cv2.INTER_AREA)


def invalid_fraction(geo):
    """Share of output pixels that fall outside the source image (should be 0 with balance=0)."""
    ones = np.full(geo["size_in"][::-1], 255, np.uint8)
    und = cv2.remap(ones, geo["map1"], geo["map2"], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return float((und == 0).mean())


def intrinsics_record(geo):
    return dict(
        source=dict(model="fisheye equidistant", K=geo["K"].tolist(), D=geo["D"].tolist(), size=list(geo["size_in"])),
        undistorted_full_res=dict(K=geo["K_new"].tolist(), size=list(geo["size_in"]), balance=cfg.UNDISTORT_BALANCE),
        stored_images=dict(model="pinhole, no distortion", K=geo["K_out"].tolist(), D=[0, 0, 0, 0],
                           size=list(cfg.OUTPUT_SIZE), pixel_centre_convention="u' = (u + 0.5) * s - 0.5"),
        invalid_pixel_fraction=invalid_fraction(geo),
    )


if __name__ == "__main__":
    print(json.dumps(intrinsics_record(build()), indent=2))
