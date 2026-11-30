# Benchmark Results (`RESULTS.md`)

All benchmarks were measured with `eval.py` on a laptop CPU (`12th Gen Intel(R) Core(TM) i5-12450H`, 12 logical cores, 7.6 GB RAM, CPU-only ONNX Runtime `CPUExecutionProvider`) using the exact `config.json` (`detection_frame_skip=2`, `det_input_size=640`) and unmodified ONNX weights (`yolov8n-face.onnx`, `w600k_mbf.onnx`).

---

## 1. Primary Video (`record_20250620_190324.mp4` — 2688x1520, 1502 frames, 60.0s @ 25.03 fps)

| Metric | Unmodified Baseline | Final Optimized | Improvement |
| --- | --- | --- | --- |
| **Speed (FPS)** | `7.29 fps` (`0.29x` real time) | **`60.82 fps`** (`2.43x` real time) | **`8.34x` faster** |
| **End-to-End Wall Time** | `207.92 s` | **`24.7 s`** | **`8.4x` faster** |
| **First / Last Tenth FPS** | `8.55` -> `6.99 fps` (`-18%`) | `54.26` -> `50.23 fps` (`-7%`) | Stable throughput |
| **Latency p50** | `6970.6 ms` | **`59.3 ms`** | **`117.5x` lower** |
| **Latency p95** | `10190.7 ms` | **`86.1 ms`** | **`118.4x` lower** |
| **Latency Worst (Max)** | `12914.0 ms` | **`108.5 ms`** | **`119.0x` lower** |
| **CPU Time** | `1534.9 CPU-s` (`7.38` cores avg) | **`109.4 CPU-s`** (`4.28` cores avg) | **`14.0x` less CPU** |
| **Peak Memory (RSS)** | `909 MB` | **`321 MB`** | **`2.83x` less RAM** |
| **Output Check** | `PASS` (6 events, 3 visitors) | **`PASS`** (6 events, 3 visitors) | **`6 / 6` baseline events matched** |

---

## 2. 4K Moving-Camera Video (`video_sample1.mp4` — 3840x2160, 240 frames, 8.0s @ 29.97 fps)

| Metric | Unmodified Baseline | Final Optimized | Improvement |
| --- | --- | --- | --- |
| **Speed (FPS)** | `8.07 fps` (`0.27x` real time) | **`40.11 fps`** (`1.34x` real time) | **`4.97x` faster** |
| **Latency p50** | `5149.1 ms` | **`59.0 ms`** | **`87.3x` lower** |
| **Latency p95** | `7618.9 ms` | **`74.0 ms`** | **`102.9x` lower** |
| **Latency Worst (Max)** | `7976.1 ms` | **`106.1 ms`** | **`75.2x` lower** |
| **CPU Time** | `249.6 CPU-s` (`7.81` cores avg) | **`33.8 CPU-s`** (`4.89` cores avg) | **`7.38x` less CPU** |
| **Peak Memory (RSS)** | `1706 MB` | **`564 MB`** | **`3.02x` less RAM** |
| **Output Check** | `PASS` (12 events, 6 visitors) | **`PASS`** (12 events, 6 visitors) | **`12 / 12` baseline events matched** |

---

## 3. Stress, Longevity & Crash-Safety Verification

### Long-Run Stability (`--repeat 3` on `record_20250620_190324.mp4` — 4506 frames, 180.0s)

- **Speed**: `57.23 fps` (`2.29x` real time), first tenth `49.97 fps` -> last tenth `51.9 fps` (`+4%`, zero slowdown)
- **Latency**: p50 `62.1 ms`, p95 `92.1 ms`, worst `260.7 ms`
- **CPU**: `347.8 CPU-s` (`4.35` cores avg, `36.2%` of logical cores)
- **Memory**: `325 MB` peak, **`+0.9 MB` growth (`+0.95 MB/min`)** — confirms the `Gallery.add` memory leak is eliminated
- **Output check**: `PASS: 18 events, 3 visitors` (all re-entries consistently matched original `face_id`s)

### Abrupt Kill Recovery (`--kill-after 5` on `record_20250620_190324.mp4`)

- Killed mid-run immediately after a database write (`TerminateProcess`), verified crops/DB/`events.jsonl` consistency, then resumed into the same `--out`:
- **Output check**: `PASS: 7 events, 3 visitors` — every entry has an exit, every DB row has its decodable JPEG crop, `events.jsonl` line, and `events.log` line.

---

## Key Optimizations Implemented

1. **Reuse Detector ONNX Session (`vcount/detector.py`, `vcount/models.py`)**: Eliminated per-frame `ort.InferenceSession` creation/teardown inside `Detector.detect()`; load once in `load_models()`.
2. **CPU Thread & Spin Policy (`vcount/models.py`)**: Switched from `ORT_PARALLEL` (`12 x 12` oversubscription) to `ORT_SEQUENTIAL` (`inter_op=1`, bounded `intra_op`, `session.intra_op.allow_spinning=0`, `ORT_ENABLE_ALL`).
3. **Rectangular Multiple-of-32 Padding (`vcount/detector.py`)**: Pad 16:9 inputs to `(384, 640)` instead of `(640, 640)` using dynamic H/W axes (~40% fewer YOLO FLOPs with zero resolution loss) + pre-threshold raw logits before `exp()`/`sigmoid()`.
4. **Zero-Copy Decoder Skip (`vcount/source.py`, `vcount/pipeline.py`)**: Use `cap.grab()` without `cap.retrieve()` on skipped frames when `detection_frame_skip > 1`, doubling decode ceiling while keeping exact `CAP_PROP_POS_MSEC` timestamps.
5. **Area-Pooled Motion Gate & Downscaled Mirror Cooldown (`vcount/pipeline.py`)**: When no tracks are active, skip redundant YOLO + mirror inference on static scenes via a `64x36` `INTER_AREA` motion check (with periodic `1.0s` heartbeat), and run mirror fallback on the already-downscaled image with a `0.5s` cooldown.
6. **Closed-Form Alignment & Quality Pre-Filter (`vcount/align.py`)**: Replaced 2x2 `np.linalg.svd` with closed-form Procrustes math and reject low-score/small/side-on detections before `cv2.warpAffine` and `cv2.Laplacian`.
7. **Recognition Cadence Throttling & Gallery Leak Fix (`vcount/pipeline.py`, `vcount/recognition.py`)**: Fixed `Gallery.add()` rebinding bug (`del lst[1]` mutates in-place so gallery stays capped at `max_per_id=8`), and skip redundant ArcFace embeddings on already-recognized tracks unless enriching gallery or nearby tracks risk crossing.
8. **Bounded Prefetch & Crash-Safe Atomic Store (`vcount/pipeline.py`, `vcount/store.py`)**: Reduced `PREFETCH_FRAMES` from `48` to `2` (cutting RAM by ~1 GB and queue-wait latency by >100x), removed unrequested synchronous full-frame PNG dumps (`save_frame`), enabled SQLite WAL, wrote JPEG crops atomically via `.tmp` + `os.replace` *before* DB commit, and reconciled both `events.jsonl` and `events.log` on crash recovery.
