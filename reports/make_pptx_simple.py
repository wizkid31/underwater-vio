"""Plain, standard-PowerPoint version of the project presentation (16:9, Office layouts).

Made to look like a deck a student builds by hand: built-in Title / Title and Content /
Two Content layouts with real placeholders, Calibri throughout, standard sizes:
title 36 pt, body 20 pt (sub-points 18 pt), tables 16 pt, captions 14 pt, footer 12 pt.
    .venv/bin/python reports/make_pptx_simple.py  ->  reports/presentation_simple_2026-11-06.pptx
"""
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).parent
FIG = HERE / "figures"
OUT = HERE / "presentation_simple_2026-11-06.pptx"
FONT = "Calibri"
NAVY, BLACK, GREY, LIGHT = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x22, 0x22, 0x22), RGBColor(0x59, 0x59, 0x59), RGBColor(0xDE, 0xEA, 0xF6)
HEAD = RGBColor(0x1F, 0x4E, 0x79)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
W = 13.333
TOTAL = 16


def style(run, size, color=BLACK, bold=False, italic=False):
    run.font.name, run.font.size, run.font.color.rgb = FONT, Pt(size), color
    run.font.bold, run.font.italic = bold, italic


def put(ph, x, y, w, h):
    ph.left, ph.top, ph.width, ph.height = Inches(x), Inches(y), Inches(w), Inches(h)


def title(s, text, n):
    t = s.shapes.title
    put(t, 0.6, 0.35, W - 1.2, 0.9)
    t.text_frame.text = text
    t.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = t.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    style(p.runs[0], 36, NAVY, bold=True)
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.28), Inches(W - 1.2), Inches(0.04))
    line.fill.solid(); line.fill.fore_color.rgb = NAVY; line.line.fill.background()
    num = s.shapes.add_textbox(Inches(W - 1.6), Inches(7.0), Inches(1.0), Inches(0.35))
    num.text_frame.text = f"{n} / {TOTAL}"
    num.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    style(num.text_frame.paragraphs[0].runs[0], 12, GREY)


def bullets(ph, items, size=20):
    """items: str (level 0) or ("sub", text) for level 1. **bold** prefix before ':' supported."""
    tf = ph.text_frame
    tf.word_wrap = True
    tf.clear()
    first = True
    for it in items:
        lvl, text = (1, it[1]) if isinstance(it, tuple) else (0, it)
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = lvl
        p.space_after = Pt(6)
        sz = size if lvl == 0 else size - 2
        for k, part in enumerate(text.split("**")):     # odd parts are **bold**
            if part:
                r = p.add_run(); r.text = part; style(r, sz, BLACK, bold=(k % 2 == 1))


def content(n, head, items, size=20):
    s = prs.slides.add_slide(prs.slide_layouts[1])
    title(s, head, n)
    put(s.placeholders[1], 0.6, 1.55, W - 1.2, 5.3)
    bullets(s.placeholders[1], items, size)
    return s


def two(n, head, left, right, size=20, ltitle=None, rtitle=None):
    s = prs.slides.add_slide(prs.slide_layouts[3])
    title(s, head, n)
    y = 1.55
    if ltitle:
        for x, t in ((0.6, ltitle), (6.9, rtitle)):
            tb = s.shapes.add_textbox(Inches(x), Inches(1.5), Inches(5.8), Inches(0.5))
            tb.text_frame.text = t; style(tb.text_frame.paragraphs[0].runs[0], 22, HEAD, bold=True)
        y = 2.05
    put(s.placeholders[1], 0.6, y, 5.9, 6.85 - y)
    put(s.placeholders[2], 6.9, y, 5.85, 6.85 - y)
    bullets(s.placeholders[1], left, size)
    bullets(s.placeholders[2], right, size)
    return s


def table(s, x, y, w, rows, widths, size=16, row_h=0.45):
    gt = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tb = gt.table
    for j, cw in enumerate(widths):
        tb.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tb.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tb.cell(i, j)
            c.text = val
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = HEAD if i == 0 else (LIGHT if i % 2 == 0 else RGBColor(0xFF, 0xFF, 0xFF))
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            style(p.runs[0], size, RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else BLACK, bold=(i == 0))
    return gt


def caption(s, text, y=6.55):
    tb = s.shapes.add_textbox(Inches(0.6), Inches(y), Inches(W - 2.4), Inches(0.45))
    tb.text_frame.word_wrap = True
    tb.text_frame.text = text
    style(tb.text_frame.paragraphs[0].runs[0], 14, GREY, italic=True)


def figure(n, head, img, cap):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, head, n)
    iw, ih = Image.open(FIG / img).size
    bw, bh = W - 1.2, 4.95
    sc = min(bw / iw, bh / ih)
    pw, ph = iw * sc, ih * sc
    s.shapes.add_picture(str(FIG / img), Inches(0.6 + (bw - pw) / 2), Inches(1.5 + (bh - ph) / 2), Inches(pw), Inches(ph))
    caption(s, cap)


def note(s, text, y):
    tb = s.shapes.add_textbox(Inches(0.6), Inches(y), Inches(W - 1.2), Inches(0.6))
    tb.text_frame.word_wrap = True
    tb.text_frame.text = text
    style(tb.text_frame.paragraphs[0].runs[0], 18, NAVY, bold=True)


# 1 ---------------------------------------------------------------- title
s = prs.slides.add_slide(prs.slide_layouts[0])
put(s.shapes.title, 0.8, 1.3, W - 1.6, 1.4)
s.shapes.title.text = "Underwater Visual Odometry"
s.shapes.title.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
style(s.shapes.title.text_frame.paragraphs[0].runs[0], 44, NAVY, bold=True)
sub = s.placeholders[1]
put(sub, 0.8, 2.7, W - 1.6, 1.0)
sub.text_frame.text = "Trajectory estimation on the AQUALOC Harbor dataset"
p2 = sub.text_frame.add_paragraph(); p2.text = "CNN-LSTM vs Visual-Inertial EKF"
for p in sub.text_frame.paragraphs:
    p.alignment = PP_ALIGN.LEFT
    style(p.runs[0], 24, GREY)
bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(3.85), Inches(2.0), Inches(0.06))
bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
tb = s.shapes.add_textbox(Inches(0.8), Inches(4.15), Inches(6.5), Inches(2.6))
tf = tb.text_frame
team = [("Team members", None), ("Janhavi Singh", "ED26M019"), ("Bhukya Kalyan Nayak", "ED26M016"),
        ("Dokku Naga Vamshi", "ED26M017"), ("Gorla Uday Kiran", "ED26M018")]
for i, (name, roll) in enumerate(team):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(4)
    r = p.add_run(); r.text = name
    style(r, 20, HEAD if roll is None else BLACK, bold=roll is None)
    if roll:
        r = p.add_run(); r.text = f"  ({roll})"; style(r, 18, GREY)

# 2 ---------------------------------------------------------------- PS + approaches
two(2, "Problem Statement and Proposed Approaches",
    ["Underwater there is **no GPS:** the robot must estimate its own motion",
     "It moves about 4 cm and turns about 2° every 0.25 s",
     "Chaining these small steps gives the full path",
     "**Challenges:** haze, low texture, glare, one downward camera",
     "Ground truth (COLMAP) used only to check the results"],
    ["**Approach 1 – CNN-LSTM:** a neural network learns each step's motion from camera images",
     ("sub", "Camera only, trained on 5 sequences"),
     "**Approach 2 – Visual-inertial EKF:** a Kalman filter combines images, IMU and pressure",
     ("sub", "No learning, no neural network"),
     "Both tested on the same 2 unseen sequences (3 and 6)"],
    ltitle="Problem statement", rtitle="Proposed approaches")

# 3 ---------------------------------------------------------------- dataset
s = content(3, "Dataset: AQUALOC Harbor", [
    "7 underwater sequences recorded in a harbour, about 25 minutes in total",
    "**Camera:** 30,260 grayscale frames, 640×512, 20 frames per second, fisheye lens",
    "**Other sensors:** IMU at 200 Hz (gyroscope + accelerometer), pressure (depth), magnetometer",
    "**Ground truth:** COLMAP camera poses for every 5th frame, 5,942 motion steps"], 20)
put(s.placeholders[1], 0.6, 1.55, W - 1.2, 2.5)
table(s, 0.6, 4.2, W - 1.2, [["Split", "Sequences", "Used for"],
      ["Development", "1, 2, 4, 5, 7", "Training and all design decisions"],
      ["Test", "3, 6", "Final evaluation only (used once)"]], [2.6, 2.6, W - 1.2 - 5.2])
caption(s, "Before use: pose format verified, 7 tracking gaps removed, scale checked with pressure, lens distortion corrected.", 5.75)

# 4 ---------------------------------------------------------------- A1 method
two(4, "Approach 1: CNN-LSTM – Method",
    ["**Data preparation**",
     ("sub", "Remove lens distortion, resize to 320×256"),
     ("sub", "Windows of 11 frames = 10 motion steps (2.5 s)"),
     ("sub", "Hazy and glare frames kept for training"),
     "**Training**",
     ("sub", "Leave-one-sequence-out cross-validation (5 folds)"),
     ("sub", "30 epochs, AdamW optimiser, learning rate 1e-4")],
    ["**Model**",
     ("sub", "ResNet-18 (pretrained on ImageNet) extracts image features"),
     ("sub", "Image motion measured between frames"),
     ("sub", "2-layer LSTM uses the recent steps"),
     ("sub", "Output: 3 translations + 3 rotations per step"),
     "**Pass rule (gate)**",
     ("sub", "Must beat the \"average step\" baseline in at least 4 of 5 folds")])

# 5 ---------------------------------------------------------------- A1 two models
two(5, "Approach 1: Model 1 vs Model 2",
    ["Compares image features directly",
     "Training error kept falling (1.0 → 0.46)",
     "But no better than the baseline on unseen data",
     "It memorised the scenes instead of learning motion",
     "**Gate: failed** (1 of 5 folds)"],
    ["A fixed step measures how far each image region moved",
     "The network sees only this motion, not the scene",
     "Cannot memorise places",
     "Rotation error more than halved",
     "**Gate: passed** (4 of 5 folds) – used as the final model"],
    ltitle="Model 1: correlation features", rtitle="Model 2: displacement field")

# 6 ---------------------------------------------------------------- A1 results
s = prs.slides.add_slide(prs.slide_layouts[5])
title(s, "Approach 1: Results on Test Sequences", 6)
table(s, 0.6, 1.65, W - 1.2, [["Error per step", "seq03: model", "seq03: baseline", "seq06: model", "seq06: baseline"],
      ["Translation", "1.30 cm", "2.78 cm", "1.42 cm", "2.38 cm"],
      ["Rotation", "0.74°", "2.01°", "0.71°", "2.22°"],
      ["Direction of travel", "15.6°", "68.1°", "15.4°", "51.2°"],
      ["Step length (true / predicted)", "2.24 / 2.97 cm", "–", "2.31 / 3.20 cm", "–"]],
      [3.6, 2.2, 2.2, 2.2, 1.93], row_h=0.55)
note(s, "The model halves the baseline's translation error and cuts rotation error by about two-thirds.", 4.7)
caption(s, "Baseline = always predict the average training step. Model trained on sequences 1, 2, 4, 5, 7; tested once.", 5.4)

# 7-8 -------------------------------------------------------------- A1 figures
figure(7, "Approach 1: Predicted Paths", "trajectory_grid_deck.png",
       "All 7 sequences, same starting point, no alignment. Dashed = ground truth, blue = CNN-LSTM. The paths end 8–17 m away.")
figure(8, "Approach 1: Position vs Time (Test Sequences)", "xyz_time_test.png",
       "x, y and z against time. The model follows the truth for the first 15–100 s, then drifts away.")

# 9 ---------------------------------------------------------------- why
s = prs.slides.add_slide(prs.slide_layouts[5])
title(s, "Approach 1: Why the Results Look Like This", 9)
table(s, 0.6, 1.55, W - 1.2, [["End-point error (m)", "seq01", "seq02", "seq04", "seq05", "seq07", "seq03", "seq06"],
      ["Model as it is", "9.4", "16.8", "7.9", "12.5", "13.6", "7.8", "8.0"],
      ["With true rotations", "12.1", "5.0", "1.4", "0.9", "2.5", "2.1", "1.8"],
      ["With true step lengths", "14.1", "17.6", "8.3", "12.3", "15.2", "5.8", "5.4"]],
      [3.33] + [1.25] * 7, size=15, row_h=0.45)
tb = s.shapes.add_textbox(Inches(0.6), Inches(3.55), Inches(W - 1.2), Inches(3.2))
tf = tb.text_frame; tf.word_wrap = True
for i, t in enumerate(["Main cause – heading drift: a small rotation error (0.7°) every step adds up over hundreds of steps",
                       "Using the true rotations cuts the error 3 to 15 times; true step lengths barely help",
                       "One camera cannot measure distance: the test robot moves slower, so steps are about 35% too long",
                       "Only 4–5 training sequences in hazy water"]):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(8)
    r = p.add_run(); r.text = "•  " + t; style(r, 20)

# 10 --------------------------------------------------------------- A2 method
two(10, "Approach 2: Visual-Inertial EKF – Method",
    ["**Images:** classical feature matching (SIFT) between frames",
     ("sub", "Gives the direction of travel and the rotation"),
     "**Gyroscope:** precise rotation; image rotations correct its slow drift",
     "**Pressure sensor:** depth",
     "**Extended Kalman filter** combines all of them"],
    ["**Distance:** no sensor measures it, so a typical speed is assumed (0.12 m/s)",
     "Magnetometer not used (disturbed by metal in the harbour)",
     "All settings chosen on development sequences only",
     "Run once on test sequences 3 and 6",
     "No neural network, no ground truth as input"])

# 11-12 ------------------------------------------------------------ A2 figures
figure(11, "Approach 2: Results – Paths", "ekf_vio_paths_test.png",
       "Left: path from the top. Middle: distance from the true position over time. Right: depth. Purple = EKF, blue = CNN-LSTM, dashed = ground truth.")
figure(12, "Approach 2: Position vs Time (Test Sequences)", "ekf_xyz_time_test.png",
       "The EKF follows all three axes on seq06; on seq03 x drifts after about 200 s.")

# 13 --------------------------------------------------------------- comparison
s = prs.slides.add_slide(prs.slide_layouts[5])
title(s, "Comparison of the Two Approaches", 13)
table(s, 0.6, 1.55, W - 1.2, [["Measure (seq03 / seq06)", "CNN-LSTM", "Visual-inertial EKF"],
      ["Translation error per step", "1.30 / 1.42 cm", "1.46 / 1.75 cm"],
      ["Rotation error per step", "0.74 / 0.71°", "0.15 / 0.19°"],
      ["Heading error at the end", "163 / 173°", "3 / 5°"],
      ["End-point error", "7.81 / 7.98 m", "2.75 / 0.98 m"],
      ["Depth (z) error", "1.41 / 0.55 m", "0.29 / 0.08 m"],
      ["Path length vs true", "1.33 / 1.38×", "1.41 / 1.45×"]],
      [4.6, 3.47, 4.06], row_h=0.5)
note(s, "The EKF gives much better paths; the CNN-LSTM is slightly better per step. Both overestimate distance.", 5.25)

# 14 --------------------------------------------------------------- conclusions
two(14, "Conclusions and Future Work",
    ["The CNN-LSTM learned real motion from images: half the baseline's error per step",
     "Its paths drift mainly because rotation errors add up",
     "The EKF keeps the heading correct: end error 1–3 m instead of about 8 m",
     "Distance is the weak point of both methods"],
    ["Add a sensor that measures distance (stereo camera or DVL)",
     "Combine both: CNN-LSTM step length + EKF rotation and depth",
     "Train with more data and more variety of speeds",
     "Test on new, unseen sequences"],
    ltitle="Conclusions", rtitle="Future work")

# 15 --------------------------------------------------------------- thank you
s = prs.slides.add_slide(prs.slide_layouts[0])
put(s.shapes.title, 0.8, 2.4, W - 1.6, 1.4)
s.shapes.title.text = "Thank You"
style(s.shapes.title.text_frame.paragraphs[0].runs[0], 54, NAVY, bold=True)
put(s.placeholders[1], 0.8, 3.9, W - 1.6, 0.8)
s.placeholders[1].text = "Questions?"
style(s.placeholders[1].text_frame.paragraphs[0].runs[0], 28, GREY)

# 16 --------------------------------------------------------------- backup
content(16, "Backup: Design Choices", [
    "**Why 30 epochs:** fixed in advance by a stopping rule and the 48-hour laptop budget",
    ("sub", "Model 1's error on unseen data was flat from epoch 5; Model 2's gains were halving"),
    "**Why 11-frame windows:** 10 labelled steps = 2.5 s of motion",
    ("sub", "Long enough for the LSTM, short enough to fit between tracking gaps and in memory"),
    "**Why a 2-layer LSTM:** standard in learned visual odometry (DeepVO)",
    ("sub", "Enough capacity without more overfitting on only 4–5 training sequences"),
    "**Gate (pass rule):** beat the average-step baseline on translation and rotation in at least 4 of 5 folds"], 20)

prs.save(OUT)
print("written", OUT, len(prs.slides), "slides")
