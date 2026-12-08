"""Lane-wise vehicle detection, tracking and counting with YOLO11n + ByteTrack."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

from stabilize import Stabilizer, warp

# COCO class ids for road users
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
COLORS = {  # BGR
    "person": (180, 105, 255),
    "bicycle": (255, 200, 0),
    "car": (80, 220, 100),
    "motorcycle": (0, 215, 255),
    "bus": (255, 140, 0),
    "truck": (40, 110, 255),
}


def crosses(p, q, a, b):
    """True if the movement p->q intersects the counting segment a-b."""

    def side(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])

    return (side(a, b, p) > 0) != (side(a, b, q) > 0) and (side(p, q, a) > 0) != (side(p, q, b) > 0)


def text(img, s, org, scale, color=(255, 255, 255), thick=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_panel(frame, lanes, per_lane, per_class, pcu_total, credit):
    h, w = frame.shape[:2]
    rows = 4 + len(lanes) + len(per_class)
    overlay = frame.copy()
    cv2.rectangle(overlay, (20, 20), (470, 40 + rows * 34), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    y = 58
    text(frame, f"Vehicles counted: {sum(per_class.values())}", (36, y), 0.9)
    y += 34
    text(frame, f"PCU: {pcu_total:.1f}", (36, y), 0.8, (0, 215, 255))
    y += 40
    for lane in lanes:
        text(frame, f"{lane['name']}: {per_lane[lane['name']]}", (36, y), 0.7)
        y += 32
    y += 10
    for name, n in sorted(per_class.items()):
        text(frame, f"{name}: {n}", (36, y), 0.7, COLORS[name])
        y += 32
    if credit:
        (tw, _), _ = cv2.getTextSize(credit, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (w - tw - 30, h - 40), (w, h), (20, 20, 20), -1)
        text(frame, credit, (w - tw - 15, h - 14), 0.6, thick=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="input video")
    ap.add_argument("--config", default="config.json", help="lane and PCU settings")
    ap.add_argument("--out", default="output", help="output folder")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w, src_h = int(cap.get(3)), int(cap.get(4))
    # downscale 4K input to at most 1920 px wide (even sizes for H.264)
    scale = min(1.0, 1920 / src_w)
    width, height = int(src_w * scale) // 2 * 2, int(src_h * scale) // 2 * 2
    # lane end points are stored as fractions of the frame size
    lanes = [
        {
            "name": lane["name"],
            "a": (int(lane["a"][0] * width), int(lane["a"][1] * height)),
            "b": (int(lane["b"][0] * width), int(lane["b"][1] * height)),
        }
        for lane in cfg["lanes"]
    ]

    # lane lines are defined on this frame; every other frame is registered to it
    cap.set(cv2.CAP_PROP_POS_FRAMES, cfg.get("reference_frame", 0))
    ok, reference = cap.read()
    if not ok:
        raise SystemExit("reference_frame is outside the video")
    stabilizer = Stabilizer(cv2.resize(reference, (width, height), interpolation=cv2.INTER_AREA))
    cap.release()
    cap = cv2.VideoCapture(args.source)

    model = YOLO(args.model)
    writer = imageio_ffmpeg.write_frames(
        str(out / "annotated.mp4"), (width, height), fps=fps, codec="libx264",
        pix_fmt_in="bgr24", quality=8, macro_block_size=2,
    )
    writer.send(None)

    last_pos = {}
    votes = defaultdict(Counter)  # track id -> class votes
    counted = set()
    events = []
    per_lane, per_class = Counter(), Counter()
    pcu_total = 0.0
    frame_no = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if scale < 1.0:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        result = model.track(
            frame, persist=True, tracker="bytetrack.yaml", classes=list(CLASSES),
            imgsz=args.imgsz, conf=args.conf, verbose=False,
            agnostic_nms=True,  # one box per vehicle, even if car/truck scores both fire
        )[0]

        to_ref = stabilizer.to_reference(frame)
        boxes = result.boxes
        if boxes.id is not None:
            for xyxy, tid, cls, conf in zip(
                boxes.xyxy.tolist(), boxes.id.int().tolist(),
                boxes.cls.int().tolist(), boxes.conf.tolist(),
            ):
                x1, y1, x2, y2 = map(int, xyxy)
                votes[tid][CLASSES[cls]] += conf
                name = votes[tid].most_common(1)[0][0]
                point = warp([((x1 + x2) / 2, y2)], to_ref)[0]  # road contact, reference coords

                if tid in last_pos and tid not in counted:
                    for lane in lanes:
                        if crosses(last_pos[tid], point, lane["a"], lane["b"]):
                            counted.add(tid)
                            per_lane[lane["name"]] += 1
                            per_class[name] += 1
                            pcu = cfg["pcu"].get(name, 0.0)
                            pcu_total += pcu
                            events.append([round(frame_no / fps, 2), tid, name, lane["name"], pcu])
                            break
                last_pos[tid] = point

                color = COLORS[name]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                if y2 - y1 > 30:  # label only nearer vehicles to avoid clutter
                    text(frame, f"{name} #{tid}", (x1, y1 - 6), 0.55, color)

        from_ref = np.linalg.inv(to_ref)
        for lane in lanes:
            a, b = warp([lane["a"], lane["b"]], from_ref).astype(int).tolist()
            cv2.line(frame, a, b, (0, 255, 255), 3)
        draw_panel(frame, lanes, per_lane, per_class, pcu_total, cfg.get("credit", ""))
        writer.send(frame.tobytes())
        frame_no += 1
        if frame_no % 100 == 0:
            print(f"frame {frame_no}  counted {len(counted)}", flush=True)

    cap.release()
    writer.close()

    with open(out / "events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "track_id", "class", "lane", "pcu"])
        w.writerows(events)

    duration = frame_no / fps
    summary = {
        "duration_s": round(duration, 2),
        "vehicles": len(events),
        "pcu": round(pcu_total, 1),
        "by_lane": {lane["name"]: per_lane[lane["name"]] for lane in lanes},
        "by_class": dict(per_class),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.bar(list(summary["by_lane"]), list(summary["by_lane"].values()), color="#2b6cb0")
    ax1.set_title("Vehicles by lane")
    ax1.tick_params(axis="x", rotation=45)
    ax2.bar(list(summary["by_class"]), list(summary["by_class"].values()), color="#2f855a")
    ax2.set_title("Vehicles by class")
    fig.tight_layout()
    fig.savefig(out / "counts.png", dpi=200)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
