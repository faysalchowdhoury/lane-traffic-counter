# Lane-wise Traffic Counter (YOLO11n + ByteTrack)

Detects, tracks and counts vehicles lane by lane in a fixed-viewpoint traffic video, and reports
Passenger Car Units (PCU).

![demo](assets/demo.gif)

## Features

- YOLO11n detection and ByteTrack tracking, running on CPU
- One counting segment per lane, each track counted at most once
- Camera-motion compensation (ORB features + homography), so counting lines stay on the road
- Class-agnostic NMS to avoid counting one vehicle as both "car" and "truck"
- Annotated MP4, per-vehicle event log (CSV), summary (JSON) and bar charts

## Run

```bash
pip install -r requirements.txt
python count.py --source data/your_video.webm
```

Lane segments, the reference frame and PCU factors are set in `config.json`. The supplied values
fit the sample video only.

## Sample results (I-495, Maryland, USA, 30.7 s clip)

| Lane | 1 | 2 | 3 | 4 | 5 | 6 | Opposite | Total |
|---|---|---|---|---|---|---|---|---|
| Vehicles | 4 | 13 | 11 | 13 | 14 | 5 | 42 | 102 |

Total: 113 PCU (car 1.0, truck/bus 2.0, motorcycle 0.5).

**Spot check.** Lanes 1 to 6 were compared with a visual check of time-space images of the
counting lines: 60 system counts against 59 vehicles. The one extra count is a pickup towing a
trailer. The opposite direction was **not** checked. This is a short check on the same clip used to
set up the lanes, not an accuracy benchmark.

## Limitations

- A towed trailer can be counted as a second vehicle.
- The pretrained COCO classes do not follow traffic-engineering vehicle classes (most pickups are
  labelled "car"), so PCU is approximate.
- The opposite carriageway is partly hidden by the median barrier.
- A 30-second clip is too short for hourly volume or peak-hour factor.

## Credits and license

- Sample video: [I495 towards i270 spur from bradley blvd](https://commons.wikimedia.org/wiki/File:I495_towards_i270_spur_from_bradley_blvd_20201123_171152609.webm)
  by G. Edward Johnson, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It was resized and
  annotated. The source video is not included in this repository.
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) is licensed under AGPL-3.0.
  Using this project must respect that license.
