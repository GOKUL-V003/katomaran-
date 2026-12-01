# Visitor Counter

Counts unique visitors in a video file or a live RTSP stream by their faces, and logs when each one enters and leaves.

Each frame goes through: face detection (YOLOv8n-face, with 5 landmarks) → tracking → ArcFace embedding (InsightFace `w600k_mbf`) → matching against known faces, or registering a new one → entry and exit events. Everything runs on the CPU with ONNX Runtime and OpenCV.

## Demo Video

Watch the system running and final scorecard walkthrough: https://youtu.be/JGpOxow1OSw

## Setup

Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py    # downloads into models/ and checks sha256
```

## Videos

Download the dataset videos into `data/` (git-ignored). Example:

```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

## Run

```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

`--source` takes a video file or an `rtsp://` URL; `--out` is the output directory.

- A file is processed to the end, then the program exits with code 0.
- A live stream runs until Ctrl+C or SIGTERM.
- If a live stream drops, it is reconnected.
- Ctrl+C or SIGTERM stops cleanly at any time: pending events are written and `metrics.json` is saved.
- Running again into an existing output directory continues it: known faces are loaded from `visitors.db`, so a returning visitor keeps their `face_id`.

## Scorecard (`eval.py`)

```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

Options:
- `--save-baseline FILE`: save scorecard and events as baseline.
- `--baseline FILE`: compare speedup and event match against a saved baseline.
- `--repeat N`: play the video N times back to back in one run (needs `ffmpeg` on `PATH`).
- `--kill-after S`: abruptly kill mid-run on next DB write, verify consistency, rerun into the same `--out`, and verify final output.

See [RESULTS.md](RESULTS.md) for full baseline vs. optimized scorecards.

## Optional Web Dashboard

An optional zero-dependency dashboard (`dashboard.py`) displays unique visitor counts, event history, throughput metrics, and cropped visitor faces from an `--out` directory:

```bash
python dashboard.py --out sample_output --port 8080
```

## Tests

```bash
pytest -v
```

## Final Configuration (`config.json`)

```json
{
  "num_threads": 0,
  "detection_frame_skip": 2,
  "det_input_size": 640,
  "det_conf": 0.5,
  "min_face_px": 32,
  "track_max_age_s": 1.0,
  "exit_grace_s": 2.0,
  "registration_min_quality": 0.5,
  "match_threshold": 0.4,
  "models": {
    "detector": "models/yolov8n-face.onnx",
    "recognizer": "models/w600k_mbf.onnx"
  }
}
```

### Assumptions & Tuning Notes
- `detection_frame_skip = 2` and `det_input_size = 640` are preserved so small distant faces (down to ~36px) and fast-moving subjects are not dropped; `Detector` pads 16:9 inputs dynamically to `(384, 640)` instead of `(640, 640)`.
- `num_threads = 0` auto-selects `min(6, max(2, logical_cores // 2))` sequential intra-op threads with `allow_spinning=0` to avoid hyper-threading oversubscription.
- `PREFETCH_FRAMES = 2` overlaps decoding with inference while keeping memory flat and per-frame latency low.
- Motion gating uses a `64x36` `INTER_AREA` thumbnail with a `1.0s` heartbeat whenever no tracks are active, assuming static-camera empty periods do not contain motionless un-tracked faces appearing instantaneously without pixel change between heartbeats.
- Sample output from `record_20250620_190324.mp4` is saved in `sample_output/` (including `visitors.db`, `events.jsonl`, `events.log`, `metrics.json`, and entry/exit face crops).

## Reference Machine Hardware

- **CPU**: 12th Gen Intel(R) Core(TM) i5-12450H (12 logical cores)
- **GPU**: NVIDIA GeForce RTX 2050 / Intel(R) UHD Graphics (unused; pipeline runs strictly on CPU via ONNX Runtime `CPUExecutionProvider`)
- **RAM**: 7.6 GB (8 GB physical)

## Output (`--out` directory)

```
events.jsonl            one JSON object per event
events.log              human-readable log: tracking, embedding, recognition, registration, entry, exit
visitors.db             SQLite (WAL mode): faces and events
metrics.json            speed figures, written at shutdown
logs/entries/YYYY-MM-DD/<face_id>_entry_<video_time_s>.jpg
logs/exits/YYYY-MM-DD/<face_id>_exit_<video_time_s>.jpg
```

## Code

```
run.py                  command line, signals, metrics.json
eval.py                 scorecard benchmark and kill/repeat tests
dashboard.py            optional web UI viewer for --out
vcount/source.py        video file (with grab-only skip) and live RTSP input
vcount/models.py        model loading and CPU thread/spin policy
vcount/detector.py      YOLOv8n-face detector (dynamic rectangular padding, logit pre-filter)
vcount/align.py         closed-form Umeyama alignment, pre-quality filter and sharpness
vcount/recognition.py   ArcFace embeddings and bounded per-visitor gallery
vcount/tracker.py       IoU tracker
vcount/visits.py        entry and exit logic
vcount/pipeline.py      motion-gated per-frame pipeline, recognition cadence, bounded prefetcher
vcount/store.py         crash-safe atomic crops, SQLite WAL, events.jsonl, events.log
tests/test_pipeline.py  unit and crash-recovery tests
```

## Model licences

- `w600k_mbf.onnx` (InsightFace `buffalo_s`): InsightFace's pretrained models are available for **non-commercial research purposes only**. See https://github.com/deepinsight/insightface#license.
- `yolov8n-face.onnx`: YOLOv8-face by derronqi (https://github.com/derronqi/yolov8-face), GPL-3.0, built on Ultralytics YOLOv8 (AGPL-3.0). The ONNX export comes from https://github.com/hpc203/yolov8-face-landmarks-opencv-dnn.

This project is a part of a hackathon run by https://katomaran.com
