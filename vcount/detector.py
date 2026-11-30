"""YOLOv8n-face detector: boxes, scores and 5 landmarks (eyes, nose, mouth corners)."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REG_MAX = 16
STRIDES = (8, 16, 32)
DFL_RANGE = np.arange(REG_MAX, dtype=np.float32)


@dataclass
class Detection:
    bbox: np.ndarray  # [x1, y1, x2, y2] float, source-frame pixels
    score: float
    kps: np.ndarray  # (5, 2): left eye, right eye, nose, left mouth, right mouth (image left/right)

    @property
    def size(self):
        return min(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1])


class Detector:
    def __init__(self, session_or_path, input_size, conf, nms_iou=0.45):
        if input_size % 32:
            raise ValueError("det_input_size must be a multiple of 32")
        if isinstance(session_or_path, (str, Path)):
            so = ort.SessionOptions()
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                str(session_or_path), sess_options=so, providers=["CPUExecutionProvider"]
            )
        else:
            self.session = session_or_path
        self.input_name = self.session.get_inputs()[0].name
        self.size = input_size
        self.conf = conf
        self.nms_iou = nms_iou
        # Threshold on raw score logits before sigmoid to avoid 8400 exp() calls per frame.
        c = min(max(float(conf), 1e-6), 1.0 - 1e-6)
        self._logit_thresh = float(np.log(c / (1.0 - c)))
        self._anchors = {}
        self._canvas = None
        self._canvas_shape = None
        self._last_resized_shape = None

    def _get_anchors(self, ch, cw):
        key = (ch, cw)
        anchors = self._anchors.get(key)
        if anchors is None:
            anchors = {}
            for s in STRIDES:
                nh, nw = ch // s, cw // s
                ys, xs = np.mgrid[0:nh, 0:nw]
                anchors[s] = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32) + 0.5
            self._anchors[key] = anchors
        return anchors

    def _get_canvas(self, ch, cw, rh, rw):
        if self._canvas_shape != (ch, cw) or self._last_resized_shape != (rh, rw):
            self._canvas = np.full((ch, cw, 3), 114, np.uint8)
            self._canvas_shape = (ch, cw)
            self._last_resized_shape = (rh, rw)
        return self._canvas

    def resize_for_detector(self, frame):
        """Downscale frame once to detector scale; reused by motion gate, normal and mirror passes."""
        h, w = frame.shape[:2]
        scale = self.size / max(h, w)
        rw, rh = round(w * scale), round(h * scale)
        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
        return resized, scale, w, h

    def detect_resized(self, resized, scale, orig_w, orig_h):
        """Run YOLOv8n-face on an already-scaled image using minimal multiple-of-32 padding."""
        rh, rw = resized.shape[:2]
        ch = ((rh + 31) // 32) * 32
        cw = ((rw + 31) // 32) * 32
        canvas = self._get_canvas(ch, cw, rh, rw)
        canvas[:rh, :rw] = resized

        # YOLO models are trained on RGB; swapRB converts the BGR canvas.
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)
        outputs = self.session.run(None, {self.input_name: blob})

        anchors_by_stride = self._get_anchors(ch, cw)
        boxes, scores, kpss = [], [], []
        for out in outputs:
            stride = ch // out.shape[2]
            p = out[0].reshape(out.shape[1], -1).T  # (cells, 64 + 1 + 15)
            logits = p[:, 4 * REG_MAX]
            keep = logits >= self._logit_thresh
            if not keep.any():
                continue
            p = p[keep]
            score = 1.0 / (1.0 + np.exp(-logits[keep]))
            anchor = anchors_by_stride[stride][keep]

            dfl = p[:, : 4 * REG_MAX].reshape(-1, 4, REG_MAX)
            dfl = np.exp(dfl - dfl.max(axis=2, keepdims=True))
            dist = (dfl / dfl.sum(axis=2, keepdims=True)) @ DFL_RANGE
            box = np.concatenate([anchor - dist[:, :2], anchor + dist[:, 2:]], axis=1) * stride
            kps = p[:, 4 * REG_MAX + 1 :].reshape(-1, 5, 3)[:, :, :2]
            kps = (kps * 2.0 + (anchor[:, None, :] - 0.5)) * stride
            boxes.append(box)
            scores.append(score)
            kpss.append(kps)
        if not boxes:
            return []

        boxes = np.concatenate(boxes) / scale
        scores = np.concatenate(scores)
        kpss = np.concatenate(kpss) / scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h)
        if len(boxes) == 1:
            return [Detection(boxes[0], float(scores[0]), kpss[0])]
        xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.conf, self.nms_iou)
        return [Detection(boxes[i], float(scores[i]), kpss[i]) for i in np.array(idx).ravel()]

    def detect(self, frame):
        """Detect faces and 5 landmarks on a BGR frame."""
        resized, scale, w, h = self.resize_for_detector(frame)
        return self.detect_resized(resized, scale, w, h)
