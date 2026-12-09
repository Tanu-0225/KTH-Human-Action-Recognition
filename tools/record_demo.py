"""Record fixed KTH test clips with the saved whole-video SVM predictions.

Requires Pillow and an FFmpeg build with libx264. Run from any directory:
    python tools/record_demo.py --dataset /path/to/KTH-dataset

This composes playback excerpts and evaluated predictions, not live inference.
It does not train a model or select examples according to correctness.
"""

import argparse
import csv
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ["boxing", "handclapping", "handwaving", "jogging", "running", "walking"]
NAMES = ["Boxing", "Hand clapping", "Hand waving", "Jogging", "Running", "Walking"]
SIZE = (1280, 960)
FPS = 25
PLAY_SECONDS = 10
SOURCE_SIZE = (160, 120)
SOURCE_BYTES = SOURCE_SIZE[0] * SOURCE_SIZE[1] * 3
NAVY = "#13243B"
GRAY = "#53657A"
GREEN = "#146B48"
ORANGE = "#A33E11"


def font(size, bold=False):
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(filename, size)
    except OSError:
        return ImageFont.load_default(size=size)


def load_cases():
    with (ROOT / "results/predictions.csv").open(newline="") as handle:
        predictions = {row["Video"]: row for row in csv.DictReader(handle)}
    cases = []
    for label, action in enumerate(ACTIONS, 1):
        filename = f"person02_{action}_d1_uncomp.avi"
        row = predictions[filename]
        if int(row["ExpectedLabel"]) != label or int(row["Person"]) != 2:
            raise ValueError(f"Unexpected test metadata for {filename}")
        prediction = int(row["BoWSVMLabel"])
        if not 1 <= prediction <= len(NAMES):
            raise ValueError(f"Invalid prediction for {filename}")
        cases.append({"Video": filename, "Action": NAMES[label-1],
                      "Prediction": NAMES[prediction-1],
                      "Correct": prediction == label, "Folder": action})
    return cases


def decode_excerpt(ffmpeg, path):
    # The same start time and duration are used for every class.
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", "0",
               "-i", str(path), "-t", str(PLAY_SECONDS), "-an",
               "-vf", f"fps={FPS},scale=160:120", "-pix_fmt", "rgb24",
               "-f", "rawvideo", "pipe:1"]
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    expected = PLAY_SECONDS * FPS * SOURCE_BYTES
    if len(result.stdout) != expected:
        raise ValueError(f"Need {PLAY_SECONDS} seconds of playback: {path}")
    return result.stdout


def grid_background(cases):
    image = Image.new("RGB", SIZE, "#F2F5FA")
    draw = ImageDraw.Draw(image)
    draw.text((40, 26), "Human Action Recognition", font=font(37, True), fill=NAVY)
    draw.text((40, 82), "KTH test clips | Held-out person 02 | Motion descriptors + linear SVM",
              font=font(23), fill=GRAY)
    for index, case in enumerate(cases):
        x, y = 40 + (index % 3) * 406, 150 + (index // 3) * 378
        draw.rounded_rectangle((x, y, x+386, y+358), radius=14,
                               fill="white", outline="#D5DFEB", width=2)
        draw.text((x+14, y+12), case["Action"], font=font(25, True), fill=NAVY)
        color = GREEN if case["Correct"] else ORANGE
        draw.text((x+14, y+47), f"Predicted: {case['Prediction']}",
                  font=font(20, True), fill=color)
    draw.text((40, 911), "First 10 seconds | Predictions use each entire source video",
              font=font(20), fill=GRAY)
    draw.text((40, 941), "Source: KTH Action Database | Schuldt, Laptev & Caputo, ICPR 2004",
              font=font(16), fill=GRAY)
    return image


def grid_frame(background, clips, index):
    image = background.copy()
    for tile, raw in enumerate(clips):
        start = index * SOURCE_BYTES
        frame = Image.frombytes("RGB", SOURCE_SIZE, raw[start:start+SOURCE_BYTES])
        frame = frame.resize((358, 268), Image.Resampling.BICUBIC)
        image.paste(frame, (54+(tile % 3)*406, 226+(tile // 3)*378))
    return image


def intro_frame():
    image = Image.new("RGB", SIZE, NAVY)
    draw = ImageDraw.Draw(image)
    draw.text((60, 110), "Human Action Recognition", font=font(48, True), fill="white")
    draw.text((60, 185), "KTH Action Database | MATLAB project, 2021",
              font=font(28), fill="#BCD1E9")
    stages = ["STIP + HOG/HOF", "Bag of visual words", "Linear SVM", "Action label"]
    for index, title in enumerate(stages):
        x = 60+index*300
        draw.rounded_rectangle((x, 330, x+270, 460), radius=12, fill="#233D5B")
        draw.text((x+135, 395), title, anchor="mm", font=font(22, True), fill="white")
        if index < 3:
            draw.text((x+284, 395), ">", anchor="mm", font=font(24, True), fill="#BCD1E9")
    draw.text((60, 570), "One fixed test clip per action: person 02, scenario d1",
              font=font(28), fill="white")
    draw.text((60, 625), "Playback excerpts with saved whole-video predictions",
              font=font(25), fill="#BCD1E9")
    draw.text((60, 860), "Source: KTH Action Database | Schuldt, Laptev & Caputo, ICPR 2004",
              font=font(20), fill="#BCD1E9")
    return image


def summary_frame(cases):
    image = Image.new("RGB", SIZE, NAVY)
    draw = ImageDraw.Draw(image)
    draw.text((60, 105), "Demo results", font=font(48, True), fill="white")
    count = sum(case["Correct"] for case in cases)
    draw.text((60, 220), f"{count} / {len(cases)} demo clips correct",
              font=font(44, True), fill="#A5E6CC")
    draw.text((60, 295), "Fixed person 02 / d1 samples; one clip per action",
              font=font(25), fill="#BCD1E9")
    y = 385
    for case in cases:
        if not case["Correct"]:
            draw.text((60, y), f"{case['Action']} predicted as {case['Prediction']}",
                      font=font(31, True), fill="#FFD5AE")
            y += 52
    draw.line((60, 500, 1220, 500), fill="#45617F", width=2)
    with (ROOT / "results/evaluation.csv").open(newline="") as handle:
        result = next(row for row in csv.DictReader(handle) if "linear SVM" in row["Method"])
    correct, total = int(result["CorrectVideos"]), int(result["TestVideos"])
    draw.text((60, 560), f"Full test set: {100*correct/total:.1f}% ({correct}/{total} videos)",
              font=font(34, True), fill="white")
    draw.text((60, 625), "Training and test subjects are separate.",
              font=font(26), fill="#BCD1E9")
    draw.text((60, 860), "Source: KTH Action Database | Schuldt, Laptev & Caputo, ICPR 2004",
              font=font(20), fill="#BCD1E9")
    return image


def record(ffmpeg, output, cases, clips):
    background = grid_background(cases)
    poster = output.with_suffix(".png")
    grid_frame(background, clips, FPS//2).save(poster)
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS),
               "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "medium",
               "-crf", "20", "-threads", "2", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(output)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        pixels = intro_frame().tobytes()
        for _ in range(2*FPS):
            process.stdin.write(pixels)
        for index in range(PLAY_SECONDS*FPS):
            process.stdin.write(grid_frame(background, clips, index).tobytes())
        pixels = summary_frame(cases).tobytes()
        for _ in range(4*FPS):
            process.stdin.write(pixels)
        process.stdin.close()
        error = process.stderr.read().decode(errors="replace")
        if process.wait() != 0:
            raise RuntimeError(error)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stderr.close()
    return poster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--output", type=Path, default=ROOT / "results/action_demo.mp4")
    args = parser.parse_args()
    ffmpeg = shutil.which(args.ffmpeg)
    if not ffmpeg:
        parser.error("FFmpeg was not found; supply its path with --ffmpeg.")
    cases = load_cases()
    clips = [decode_excerpt(ffmpeg, args.dataset / case["Folder"] / case["Video"])
             for case in cases]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    poster = record(ffmpeg, args.output, cases, clips)
    case_file = args.output.with_name(args.output.stem+"_cases.csv")
    with case_file.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Video", "Action", "Prediction", "Correct"])
        writer.writeheader()
        writer.writerows({key: case[key] for key in writer.fieldnames} for case in cases)
    print(f"Video: {args.output}\nPoster: {poster}\nCases: {case_file}")
    print(f"Demo: {sum(case['Correct'] for case in cases)}/{len(cases)} correct")


if __name__ == "__main__":
    main()
