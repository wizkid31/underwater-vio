"""Editable PowerPoint version of presentation_2026-11-06 (15 slides, 16:9).

Text boxes, native tables and shapes throughout so everything can be edited in PowerPoint
or Keynote; figures are inserted as pictures. Text in **double asterisks** is bold.
    .venv/bin/python reports/make_pptx.py  ->  reports/presentation_2026-11-06.pptx
"""
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Pt

HERE = Path(__file__).parent
FIG = HERE / "figures"
OUT = HERE / "presentation_2026-11-06.pptx"

INK, MUTE, BLUE, DEEP = "16222E", "5B6470", "2A6F97", "0D2A3D"
LINE, SOFT, RED, GREEN, AMBER, TEAL = "D5DDE5", "F3F7FA", "C1121F", "2D6A4F", "B06A00", "4CC3D3"
FONT = "Helvetica Neue"

prs = Presentation()
prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)   # 13.333 x 7.5 in
PX = 12192000 / 1280                                               # EMU per design pixel (1280x720 grid)


def px(v):
    return Emu(int(v * PX))


def rgb(h):
    return RGBColor.from_string(h)


def runs(par, text, size, color=INK, bold=False):
    for i, part in enumerate(re.split(r"\*\*", text)):
        if not part:
            continue
        r = par.add_run()
        r.text = part
        r.font.size, r.font.name = Pt(size), FONT
        r.font.bold = bold or (i % 2 == 1)
        r.font.color.rgb = rgb(color)


def textbox(s, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
            bullets=False, space=6):
    tb = s.shapes.add_textbox(px(x), px(y), px(w), px(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Emu(0)
    for i, t in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        runs(p, ("•  " if bullets else "") + t, size, color, bold)
    return tb


def rect(s, x, y, w, h, fill=SOFT, line=LINE, dash=False, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    r = s.shapes.add_shape(shape, px(x), px(y), px(w), px(h))
    r.fill.solid(); r.fill.fore_color.rgb = rgb(fill)
    if line:
        r.line.color.rgb = rgb(line); r.line.width = Pt(1.5 if dash else 0.75)
        if dash:
            r.line.dash_style = 4
    else:
        r.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        r.adjustments[0] = 0.06
    r.shadow.inherit = False
    return r


def header(s, kicker, title, n=None):
    textbox(s, 72, 40, 1136, 20, kicker.upper(), 11, BLUE, bold=True)
    textbox(s, 72, 62, 1136, 50, title, 27, DEEP, bold=True)
    if n:
        textbox(s, 1180, 690, 60, 16, str(n), 10, MUTE, align=PP_ALIGN.RIGHT)


def foot(s, text):
    textbox(s, 72, 690, 1080, 18, text, 10, MUTE)


def card(s, x, y, w, h, title, body, size=13, title_color=DEEP):
    rect(s, x, y, w, h)
    textbox(s, x + 18, y + 14, w - 36, 26, title, 14, title_color, bold=True)
    textbox(s, x + 18, y + 44, w - 36, h - 54, body, size, INK, bullets=isinstance(body, list))


def callout(s, y, text, red=False):
    rect(s, 72, y, 1136, 60, fill="FDF4F4" if red else SOFT, line=None, shape=MSO_SHAPE.RECTANGLE)
    rect(s, 72, y, 6, 60, fill=RED if red else BLUE, line=None, shape=MSO_SHAPE.RECTANGLE)
    textbox(s, 94, y + 8, 1100, 46, text, 14, INK, anchor=MSO_ANCHOR.MIDDLE)


def flow(s, y, items, h=74):
    n = len(items)
    arrow = 26
    w = (1136 - arrow * (n - 1)) / n
    x = 72
    for i, (head, body, fixed, *_) in enumerate(items):
        rect(s, x, y, w, h, line=BLUE if fixed else LINE, dash=fixed)
        textbox(s, x + 8, y + 8, w - 16, 20, head, 12, DEEP, bold=True, align=PP_ALIGN.CENTER)
        textbox(s, x + 8, y + 30, w - 16, h - 34, body, 10.5, INK, align=PP_ALIGN.CENTER, space=0)
        x += w
        if i < n - 1:
            textbox(s, x, y + h / 2 - 12, arrow, 24, items[i + 1][3] if len(items[i + 1]) > 3 else "→", 16, MUTE,
                    align=PP_ALIGN.CENTER)
            x += arrow


def table(s, x, y, w, rows, widths=None, size=12, head_size=10, row_h=30, colors=None, right_from=1):
    nr, nc = len(rows), len(rows[0])
    gt = s.shapes.add_table(nr, nc, px(x), px(y), px(w), px(row_h * nr))
    tb = gt.table
    widths = widths or [w / nc] * nc
    for j, cw in enumerate(widths):
        tb.columns[j].width = px(cw)
    for i in range(nr):
        tb.rows[i].height = px(row_h)
        for j in range(nc):
            c = tb.cell(i, j)
            c.fill.solid(); c.fill.fore_color.rgb = rgb("EEF3F7" if i == 0 else "FFFFFF")
            c.margin_left = c.margin_right = Emu(int(6 * PX)); c.margin_top = c.margin_bottom = Emu(int(3 * PX))
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (i > 0 and j >= right_from) else PP_ALIGN.LEFT
            col = MUTE if i == 0 else ((colors or {}).get((i, j), INK))
            runs(p, rows[i][j], head_size if i == 0 else size, col, bold=(i == 0) or (colors or {}).get((i, j)) is not None)
    return gt


def picture(s, path, x, y, w, h):
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    s.shapes.add_picture(str(path), px(x + (w - pw) / 2), px(y + (h - ph) / 2), px(pw), px(ph))


def new():
    return prs.slides.add_slide(prs.slide_layouts[6])


# ---------------------------------------------------------------- 1 title
s = new()
rect(s, 0, 0, 12, 720, fill=BLUE, line=None, shape=MSO_SHAPE.RECTANGLE)
pw = 580
img = Image.open(FIG / "title_bg.jpg")
crop = img.crop((int(img.width * 0.45), 0, img.width, img.height))
crop_path = FIG / "title_bg_panel.jpg"
crop.save(crop_path, quality=90)
s.shapes.add_picture(str(crop_path), px(700), px(0), px(pw), px(720))
textbox(s, 80, 84, 600, 20, "AQUALOC HARBOR · PROJECT PRESENTATION", 11, BLUE, bold=True)
textbox(s, 80, 116, 600, 150, ["Underwater", "Visual Odometry"], 50, DEEP, bold=True, space=0)
textbox(s, 80, 288, 560, 90, "Estimating an underwater robot's trajectory from its camera and onboard sensors: "
        "**CNN-LSTM** vs **visual‑inertial EKF**", 17, "4A5866")
textbox(s, 80, 428, 470, 18, "TEAM", 10, BLUE, bold=True)
team = [("Janhavi Singh", "ED26M019"), ("Bhukya Kalyan Nayak", "ED26M016"),
        ("Dokku Naga Vamshi", "ED26M017"), ("Gorla Uday Kiran", "ED26M018")]
rect(s, 80, 452, 470, 2, fill=DEEP, line=None, shape=MSO_SHAPE.RECTANGLE)
for i, (name, roll) in enumerate(team):
    y = 458 + i * 47
    textbox(s, 82, y + 10, 330, 26, name, 15, INK)
    textbox(s, 400, y + 12, 148, 24, roll, 12, MUTE, align=PP_ALIGN.RIGHT)
    rect(s, 80, y + 46, 470, 1, fill=LINE, line=None, shape=MSO_SHAPE.RECTANGLE)

# ---------------------------------------------------------------- 2 PS + approaches
s = new()
header(s, "Problem statement", "Where did the robot go? Estimate its path without GPS", 2)
textbox(s, 72, 130, 540, 160, ["Underwater there is **no GPS**: a robot must work out its own motion.",
        "Between frames 0.25 s apart it moves about **4 cm** and turns about **2°**; chaining hundreds of such steps gives the path."],
        16, bullets=True, space=10)
textbox(s, 668, 130, 540, 160, ["Hard conditions: **haze, low texture, glare**, a single downward camera.",
        "Goal: estimate the trajectory and compare it with the ground truth (COLMAP), which is used **only for scoring**."],
        16, bullets=True, space=10)
card(s, 72, 330, 556, 190, "Approach 1 · CNN-LSTM (learned, camera only)",
     "A neural network looks at consecutive frames and predicts each step's motion (3 translations + 3 rotations). "
     "Trained on 5 sequences, tested once on 2 unseen ones.", 14)
card(s, 652, 330, 556, 190, "Approach 2 · Visual-inertial EKF (no learning)",
     "A Kalman filter combines classical image matching, the gyroscope/accelerometer and the pressure sensor. "
     "Same 2 test sequences; no CNN-LSTM, no ground truth as input.", 14)

# ---------------------------------------------------------------- 3 dataset
s = new()
header(s, "Dataset", "AQUALOC Harbor: 7 sequences, ~25 minutes underwater", 3)
for i, (big, small) in enumerate([("30,260", "grayscale camera frames, 640×512, 20 per second, fisheye lens, looking down"),
                                  ("200 Hz", "IMU (gyroscope + accelerometer); plus pressure (depth) and magnetometer"),
                                  ("5,942", "labelled motion steps from COLMAP ground-truth poses (every 5th frame)")]):
    x = 72 + i * 388
    rect(s, x, 130, 360, 120)
    textbox(s, x + 20, 142, 320, 56, big, 38, BLUE, bold=True)
    textbox(s, x + 20, 200, 320, 44, small, 12, MUTE)
table(s, 72, 285, 1136, [["Role", "Sequences", "Use"],
      ["**Development**", "1, 2, 4, 5, 7", "Training and all design decisions (cross-validation: train on 4, check on the 5th)"],
      ["**Test**", "3, 6", "Untouched until one final run of each approach"],
      ["**Checks before use**", "all", "Pose format proven from images (0.39°); 7 tracking gaps split out; metric scale confirmed with pressure; lens distortion removed and verified"]],
      widths=[200, 150, 786], size=13, row_h=44, right_from=99)

# ---------------------------------------------------------------- 4 A1 pipeline
s = new()
header(s, "Approach 1 · CNN-LSTM", "From raw video to a trained model", 4)
flow(s, 130, [("Clean labels", "gaps split, scale checked, relative steps", False),
              ("Prepare images", "undistort, 320×256, haze/glare flagged (kept)", False),
              ("Windows", "11 frames = 10 steps, 1,170 windows", False),
              ("Train", "leave-one-sequence-out, 5 folds, 30 epochs", False),
              ("Gate", "beat \"average step\" baseline in ≥ 4 of 5 folds", False)], h=90)
textbox(s, 72, 260, 540, 300, ["**Design measured, not guessed:** images move ~9 px between frames, so the matching range is ±48 px at 1/4 resolution.",
        "**Pretrained features:** ResNet-18 (ImageNet), first layers frozen."], 16, bullets=True, space=12)
textbox(s, 668, 260, 540, 300, ["**Constraints:** free, one MacBook Air, 48 hours: about 15.5 h of training in total.",
        "**Rules fixed before results:** the gate, the epoch count and the scoring were written down in advance."], 16, bullets=True, space=12)

# ---------------------------------------------------------------- 5 A1 model
s = new()
header(s, "Approach 1 · model", "First model memorised the scenes; the second sees only motion", 5)
card(s, 72, 130, 556, 170, "Model 1 · correlation features: gate failed (1 / 5)",
     "Training loss fell 1.0 → 0.46, but on unseen sequences it was no better than predicting the average step. "
     "With 4 training sequences it learned what places look like, not how motion looks.", 13, RED)
card(s, 652, 130, 556, 170, "Model 2 · displacement field: gate passed (4 / 5)",
     "A fixed (not learned) step measures how far each image region moved; the network only sees that motion, "
     "so it cannot memorise places.", 13, GREEN)
flow(s, 340, [("Two frames", "grayscale", False), ("ResNet-18", "frozen features", False),
              ("Displacement field", "best match per cell, no learning", True), ("CNN head", "learned", False),
              ("2-layer LSTM", "recent steps", False), ("Step", "3 translations + 3 rotations", False)], h=90)

# ---------------------------------------------------------------- 6 A1 results
s = new()
header(s, "Approach 1 · results", "Clearly better than the baseline, on development and test data", 6)
textbox(s, 72, 122, 540, 20, "Cross-validation (development sequences), model 2", 12, MUTE)
G = GREEN
table(s, 72, 146, 540, [["Held out", "Translation, cm\nmodel / baseline", "Rotation, °\nmodel / baseline"],
      ["seq01", "2.77 / 2.56", "0.65 / 1.63"], ["seq02", "2.07 / 3.70", "0.84 / 2.30"],
      ["seq04", "2.28 / 5.52", "1.04 / 2.45"], ["seq05", "1.36 / 3.05", "0.94 / 2.00"],
      ["seq07", "2.19 / 4.45", "1.35 / 2.54"]], widths=[120, 210, 210], size=13, row_h=36)
textbox(s, 668, 122, 540, 20, "Final test, run once (trained on 1, 2, 4, 5, 7)", 12, MUTE)
table(s, 668, 146, 540, [["Per step", "seq03\nmodel / base", "seq06\nmodel / base"],
      ["Translation error", "1.30 / 2.78 cm", "1.42 / 2.38 cm"], ["Rotation error", "0.74 / 2.01°", "0.71 / 2.22°"],
      ["Direction error", "15.6 / 68.1°", "15.4 / 51.2°"], ["Step length true / pred", "2.24 / 2.97 cm", "2.31 / 3.20 cm"]],
      widths=[200, 170, 170], size=13, row_h=36,
      colors={(1, 1): G, (1, 2): G, (2, 1): G, (2, 2): G, (3, 1): G, (3, 2): G, (4, 1): AMBER, (4, 2): AMBER})
callout(s, 590, "Per step, the model halves the baseline's error and cuts rotation error by about two-thirds. "
        "Baseline = always predict the average training step.")

# ---------------------------------------------------------------- 7-8 A1 figures
for n, kick, title, img, note in [
        (7, "Approach 1 · trajectories", "But chained into a path, it ends 8–17 m away", "trajectory_grid_deck.png",
         "Top view, every path from the same start and heading, no alignment. Dashed: ground truth; blue: CNN-LSTM. Test sequences in red."),
        (8, "Approach 1 · position over time", "x, y, z against time: close at first, then drifting", "xyz_time_test.png",
         "Test sequences 3 and 6. The model follows the truth for the first 15–100 s, then drifts; z (roughly depth) drifts by up to 3 m.")]:
    s = new()
    header(s, kick, title, n)
    picture(s, FIG / img, 72, 118, 1136, 560)
    foot(s, note)

# ---------------------------------------------------------------- 9 why
s = new()
header(s, "Approach 1 · why the results are the way they are", "Good steps, poor path: small rotation errors add up", 9)
rows = [["End-point error, same start (m)", "seq01", "seq02", "seq04", "seq05", "seq07", "seq03", "seq06"],
        ["Model as it is", "9.4", "16.8", "7.9", "12.5", "13.6", "7.8", "8.0"],
        ["…with true rotations", "12.1", "5.0", "1.4", "0.9", "2.5", "2.1", "1.8"],
        ["…with true step lengths", "14.1", "17.6", "8.3", "12.3", "15.2", "5.8", "5.4"],
        ["Heading error at the end", "60°", "105°", "95°", "143°", "52°", "163°", "173°"]]
table(s, 72, 122, 1136, rows, widths=[324] + [116] * 7, size=13, row_h=34,
      colors={(2, j): GREEN for j in range(2, 8)})
card(s, 72, 320, 364, 200, "1 · Heading drift (main cause)",
     "0.7° error per step, chained over 500–1,000 steps with nothing to correct it, so every later step points the wrong way. True rotations cut the error 3–15×.", 13)
card(s, 458, 320, 364, 200, "2 · Distance from one camera",
     "A single camera can't measure distance; the model learns it from training speeds. Test robot is ~2× slower, so steps are ~35% too long.", 13)
card(s, 844, 320, 364, 200, "3 · Little, hard data",
     "Only 4–5 training sequences, hazy water; seq01 (most haze) fails on step length.", 13)

# ---------------------------------------------------------------- 10 A2 method
s = new()
header(s, "Approach 2 · visual-inertial EKF", "Let each sensor do what it is good at", 10)
flow(s, 130, [("Images", "CLAHE + SIFT + essential matrix (classical)", False),
              ("Direction of travel", "and rotation between frames", False),
              ("Extended Kalman filter", "15 states: position, velocity, attitude, sensor biases", True, "→"),
              ("IMU 200 Hz", "gyroscope, accelerometer", False, "←"),
              ("Pressure", "depth", False, "←")], h=96)
textbox(s, 72, 270, 540, 330, ["**Gyroscope** gives precise rotation; the **image rotations correct its slow bias**, which removes heading drift.",
        "**Images** give the direction of travel (92% of steps matched on the test sequences); outliers rejected by a gate.",
        "**Pressure** gives depth directly."], 15, bullets=True, space=12)
textbox(s, 668, 270, 540, 330, ["**Distance:** no sensor here measures it, so it comes from a typical-speed assumption (0.12 m/s).",
        "**Magnetometer** switched off: harbour metal distorts it.",
        "All settings fixed on the development sequences; **run once** on 3 and 6. Ground truth only for scoring."],
        15, bullets=True, space=12)

# ---------------------------------------------------------------- 11-12 A2 figures
for n, kick, title, img, note in [
        (11, "Approach 2 · results", "Heading stays right: the EKF ends 1–3 m off", "ekf_vio_paths_test.png",
         "Left: top view, same start. Middle: distance from the true position over time. Right: z against time. Purple: EKF; blue: CNN-LSTM; dashed: ground truth."),
        (12, "Approach 2 · position over time", "x, y, z against time: EKF vs CNN-LSTM vs ground truth", "ekf_xyz_time_test.png",
         "seq06: the EKF follows all three axes. seq03: x drifts after ~200 s. Overshooting peaks show the distance overestimate (~1.4×).")]:
    s = new()
    header(s, kick, title, n)
    picture(s, FIG / img, 72, 118, 1136, 560)
    foot(s, note)

# ---------------------------------------------------------------- 13 comparison
s = new()
header(s, "Comparison · test sequences 3 and 6", "The EKF wins on the path; the CNN-LSTM per step", 13)
rows = [["Measure (seq03 / seq06)", "Approach 1 · CNN-LSTM", "Approach 2 · visual-inertial EKF"],
        ["Translation error per step", "1.30 / 1.42 cm", "1.46 / 1.75 cm"],
        ["Rotation error per step", "0.74 / 0.71°", "0.15 / 0.19°"],
        ["Heading error at the end", "163 / 173°", "3 / 5°"],
        ["End-point error (same start)", "7.81 / 7.98 m", "2.75 / 0.98 m"],
        ["Path error, RMSE (same start)", "2.99 / 4.72 m", "1.67 / 0.64 m"],
        ["z (≈ depth) error, RMSE", "1.41 / 0.55 m", "0.29 / 0.08 m"],
        ["Path length vs true", "1.33 / 1.38×", "1.41 / 1.45×"],
        ["Uses", "camera only, learned", "camera + IMU + pressure, no learning"]]
cols = {(1, 1): GREEN, (7, 1): AMBER, (7, 2): AMBER}
cols.update({(i, 2): GREEN for i in range(2, 7)})
table(s, 72, 122, 1136, rows, widths=[436, 350, 350], size=14, row_h=40, colors=cols)
callout(s, 600, "Both get distance wrong in the same way (~1.4× too long): neither has a sensor that measures it. "
        "The EKF's advantage is rotation and depth, which keep the path on course.")

# ---------------------------------------------------------------- 14 conclusions
s = new()
header(s, "Conclusions", "What we learned and what comes next", 14)
card(s, 72, 130, 556, 290, "Findings", [
    "A CNN-LSTM can learn real motion from underwater images: about half the baseline's error per step.",
    "Its paths drift mainly because rotation errors add up, not because of step size.",
    "A gyroscope corrected by images fixes heading: end error 1–3 m instead of ~8 m.",
    "Distance remains the weak point of both: one camera cannot measure it."], 15)
card(s, 652, 130, 556, 290, "Next steps", [
    "A sensor that measures distance: stereo camera, Doppler velocity log (DVL) or known altitude.",
    "Combine the two: CNN-LSTM step length + EKF rotation and depth.",
    "Train with more speed variety and more data; repeat with several seeds.",
    "Test on new, untouched sequences."], 15)

# ---------------------------------------------------------------- 15 thanks
s = new()
rect(s, 0, 0, 1280, 720, fill=DEEP, line=None, shape=MSO_SHAPE.RECTANGLE)
rect(s, 0, 0, 12, 720, fill=TEAL, line=None, shape=MSO_SHAPE.RECTANGLE)
textbox(s, 80, 230, 1000, 20, "THANK YOU", 12, "9FD0EA", bold=True)
textbox(s, 80, 260, 1000, 80, "Questions?", 48, "FFFFFF", bold=True)
textbox(s, 80, 360, 1000, 120, ["Approach 1 · CNN-LSTM: learned motion from images, ~8 m drift from heading errors.",
        "Approach 2 · Visual-inertial EKF: images + IMU + pressure, 1–3 m end error."], 18, "CFE2EE", space=12)

prs.save(OUT)
print("written", OUT, len(prs.slides), "slides")
