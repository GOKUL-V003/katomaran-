"""Per-frame processing: detect -> track -> recognise/register -> entry/exit events."""
import queue
import threading
import time

import cv2
import numpy as np

from .align import align_face, face_quality, pre_quality
from .detector import Detection
from .recognition import Gallery
from .tracker import Tracker
from .visits import Visits


def crop_face(frame, bbox, margin=0.25):
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    h, w = frame.shape[:2]
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    return frame[y1:y2, x1:x2].copy()


def unmirror(dets, width):
    """Detections found on a horizontally flipped frame, in the original frame's coordinates."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        kps = d.kps[[1, 0, 2, 4, 3]].copy()  # left and right swap in a mirror image
        kps[:, 0] = width - kps[:, 0]
        out.append(Detection(np.array([width - x2, y1, width - x1, y2], np.float32), d.score, kps))
    return out


def _boxes_close(b1, b2, pad_ratio=0.5):
    """True when two boxes are close enough that a crossing identity swap is plausible."""
    w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
    pad = max(w1, h1) * pad_ratio
    return not (b1[2] + pad < b2[0] or b2[2] + pad < b1[0] or b1[3] + pad < b2[1] or b2[3] + pad < b1[1])


class Pipeline:
    def __init__(self, cfg, detector, embedder, store):
        self.detector = detector
        self.embedder = embedder
        self.store = store
        self.log = store.log
        self.skip = max(1, int(cfg["detection_frame_skip"]))
        self.min_face_px = cfg["min_face_px"]
        self.registration_min_quality = cfg["registration_min_quality"]
        self.gallery = Gallery(cfg["match_threshold"])
        for face_id, emb in store.load_faces():
            self.gallery.add(face_id, emb)
        self.tracker = Tracker(cfg["track_max_age_s"])
        self.visits = Visits(cfg["exit_grace_s"])
        self.frame_idx = 0

        # Motion gate and recognition cadence state
        self._last_det_thumb = None
        self._last_det_t = -1e9
        self._last_mirror_t = -1e9
        self._motion_heartbeat_s = float(cfg.get("motion_heartbeat_s", 1.0))
        self._mirror_cooldown_s = float(cfg.get("mirror_cooldown_s", 0.5))
        self._rec_enrich_s = float(cfg.get("rec_enrich_interval_s", 0.25))
        self._rec_verify_s = float(cfg.get("rec_verify_interval_s", 0.75))

        self.log.info("start: %d known faces", len(self.gallery.embs))

    def _has_motion(self, resized):
        """Area-pooled 64x36 motion check on the already-downscaled image (immune to H.264 noise)."""
        thumb = cv2.resize(resized, (64, 36), interpolation=cv2.INTER_AREA)[:, :, 1]
        prev = self._last_det_thumb
        if prev is None or prev.shape != thumb.shape:
            self._last_det_thumb = thumb
            return True
        diff = cv2.absdiff(thumb, prev)
        moved = int(np.count_nonzero(diff > 10)) >= 4
        if moved:
            self._last_det_thumb = thumb
        return moved

    def _needs_recognition(self, tr, active_tracks, t):
        if tr.face_id is None:
            return True
        if tr.last_rec_t < 0:
            return True
        for other in active_tracks:
            if other is not tr and _boxes_close(tr.det.bbox, other.det.bbox):
                return True
        if self.gallery.count(tr.face_id) < self.gallery.max_per_id:
            return (t - tr.last_rec_t) >= self._rec_enrich_s
        return (t - tr.last_rec_t) >= self._rec_verify_s

    def process(self, frame, t):
        self.frame_idx += 1
        if (self.frame_idx - 1) % self.skip or frame is None:
            return  # detection runs on every `detection_frame_skip`-th frame

        resized, scale, w, h = self.detector.resize_for_detector(frame)
        motion = self._has_motion(resized)
        if not self.tracker.tracks and not motion and (t - self._last_det_t) < self._motion_heartbeat_s:
            for ev in self.visits.expire(t):
                self.store.add_event(ev)
            self.store.flush()
            return

        self._last_det_t = t
        dets = self.detector.detect_resized(resized, scale, w, h)
        if not dets and (t - self._last_mirror_t) >= self._mirror_cooldown_s and (motion or not self.tracker.tracks):
            self._last_mirror_t = t
            # Mirror on the already-downscaled image rather than copying the full-resolution frame.
            dets = unmirror(
                self.detector.detect_resized(np.ascontiguousarray(resized[:, ::-1]), scale, w, h), w
            )
        dets = [d for d in dets if d.size >= self.min_face_px]
        matched, new, removed = self.tracker.update(dets, t)
        for tr in new:
            tr.first_crop = crop_face(frame, tr.det.bbox)
            self.log.info("t=%.2f tracking start track=%d bbox=%s", t, tr.track_id, tr.det.bbox.astype(int).tolist())
        for tr in removed:
            self.log.info("t=%.2f tracking lost track=%d face_id=%s", t, tr.track_id, tr.face_id)

        active = matched + new
        for tr in active:
            if self._needs_recognition(tr, active, t):
                self._recognise(tr, frame, t)
            if tr.face_id is None:
                continue
            ev = self.visits.seen(
                tr.face_id, t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox), tr.first_t, tr.first_bbox, tr.first_crop
            )
            if ev:
                self.store.add_event(ev)
        for ev in self.visits.expire(t):
            self.store.add_event(ev)
        self.store.flush()

    def _recognise(self, tr, frame, t):
        if pre_quality(tr.det) < self.registration_min_quality:
            return  # fast reject before warpAffine + Laplacian
        aligned = align_face(frame, tr.det)
        quality = face_quality(tr.det, aligned)
        if quality < self.registration_min_quality:
            return  # blurry, small or side-on: wait for a better crop
        tr.last_rec_t = t
        emb = self.embedder.embed(aligned)
        best_id, sim = self.gallery.match(emb)
        self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.3f", t, tr.track_id, quality, best_id, sim)

        if tr.face_id is None:
            if best_id is not None:
                tr.face_id = best_id
                self.log.info("t=%.2f recognition track=%d face_id=%d sim=%.3f", t, tr.track_id, best_id, sim)
            else:
                tr.face_id = self.store.add_face(emb, t)
                self.gallery.add(tr.face_id, emb)
                self.log.info("t=%.2f registration face_id=%d track=%d quality=%.2f", t, tr.face_id, tr.track_id, quality)
            return

        own = self.gallery.similarity(tr.face_id, emb)
        if best_id is not None and best_id != tr.face_id and own < self.gallery.threshold:
            # The tracker followed the wrong face (people crossing): switch identity from here on.
            self.log.info("t=%.2f recognition track=%d face_id=%d->%d sim=%.3f", t, tr.track_id, tr.face_id, best_id, sim)
            tr.face_id = best_id
            tr.first_t, tr.first_bbox, tr.first_crop = t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox)
        elif own >= self.gallery.threshold:
            self.gallery.add(tr.face_id, emb)

    def finish(self):
        """End of a file: close every open visit."""
        for ev in self.visits.close_all():
            self.store.add_event(ev)
        self.store.flush()


PREFETCH_FRAMES = 2  # tiny bounded buffer overlaps decode with inference while minimizing latency & RAM
END = object()


class Prefetcher:
    """Reads the source on a background thread, up to `depth` frames ahead of the frame loop."""

    def __init__(self, source, depth=PREFETCH_FRAMES, skip=1):
        self.source = source
        self.skip = max(1, int(skip))
        self.queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        idx = 0
        can_skip_decode = self.skip > 1 and not getattr(self.source, "is_live", False)
        while not self._stop.is_set():
            decode = not (can_skip_decode and (idx % self.skip) != 0)
            try:
                item = self.source.read(timeout=0.5, decode=decode)
            except TypeError:
                item = self.source.read(timeout=0.5)
            idx += 1
            if item is None and self.source.ended:
                item = END
            while not self._stop.is_set():
                try:
                    self.queue.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass
            if item is END:
                return

    def get(self, timeout=0.5):
        """Next (frame, video_time_s, read_time), END after the last frame, or None if nothing came in time."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)


def run(pipeline, source, stop):
    """Frame loop. Returns the metrics.json dict."""
    latencies, done = [], []  # per frame: read-to-finished in ms, finish time in s since start
    frames = Prefetcher(source, skip=pipeline.skip)
    ended = False
    start = time.perf_counter()
    try:
        while not stop.is_set():
            item = frames.get()
            if item is END:
                ended = True
                break
            if item is None:
                continue
            frame, video_t, read_t = item
            pipeline.process(frame, video_t)
            now = time.perf_counter()
            latencies.append((now - read_t) * 1000.0)
            done.append(now - start)
    finally:
        frames.close()
    wall = time.perf_counter() - start
    if ended:
        pipeline.finish()

    lat = np.array(latencies) if latencies else np.zeros(1)
    return {
        "frames_read": source.frames_read,
        "frames_processed": len(latencies),
        "wall_s": round(wall, 2),
        "fps": round(len(latencies) / wall, 2) if wall > 0 else 0.0,
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        "latency_ms_max": round(float(lat.max()), 1),
        "fps_by_tenth": fps_by_tenth(done),
    }


def fps_by_tenth(done):
    """Throughput over each tenth of the run (equal frame counts): shows a pipeline that slows down as it runs."""
    if len(done) < 20:
        return []
    edges = np.linspace(0, len(done), 11).astype(int)
    t = np.concatenate([[0.0], done])
    return [round(float((b - a) / max(t[b] - t[a], 1e-9)), 2) for a, b in zip(edges[:-1], edges[1:])]
