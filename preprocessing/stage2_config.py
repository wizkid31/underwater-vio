"""Frozen stage-2 settings. Every value here is documented in STAGE2_REPORT.md.

Thresholds were reviewed on the development sequences only (seq01, 02, 04, 05, 07);
seq03 and seq06 are the final test sequences and were not used for any choice.
"""
DEV_SEQUENCES = (1, 2, 4, 5, 7)
TEST_SEQUENCES = (3, 6)

# Frame-quality flags, computed on the raw (uncorrected) image.
# "low_texture" was first called "featureless"; review showed it marks hazy frames that
# still have texture, so it was renamed. Thresholds unchanged.
LOW_TEXTURE_MAX_SHARPNESS = 30.0   # variance of the Laplacian
LOW_TEXTURE_MAX_CONTRAST = 12.0    # standard deviation of pixel values
GLARE_SAT_LEVEL = 250              # a pixel at or above this counts as saturated
GLARE_MAX_FRACTION = 0.20
EXPOSURE_JUMP_MEAN = 10.0          # change in mean brightness, grey levels
NEAR_DUP_MEAN_ABS_DIFF = 0.5       # mean |difference| on an 80x64 thumbnail, grey levels
THUMB_SIZE = (80, 64)

# Geometric preprocessing (deterministic, applied once and stored).
UNDISTORT_BALANCE = 0.0            # 0 = crop to valid pixels only
OUTPUT_SIZE = (320, 256)           # width, height

# Windows.
WINDOW_KEYFRAMES = 11              # 11 images, 10 relative-motion targets
WINDOW_STRIDE_STEPS = 5
# Training uses every geometrically valid window (decision after the threshold review).
# The originally approved filter is still evaluated and recorded for traceability only.
TRAINING_FILTER = "none"
ORIGINAL_FILTER_MAX_FRACTION = 0.20  # low-texture or glare keyframes per window (not applied)
MIN_EVAL_WINDOWS_WARNING = 30
