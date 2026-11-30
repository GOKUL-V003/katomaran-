"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort

from .detector import Detector
from .recognition import Embedder


def set_threads(num_threads):
    """Choose CPU thread counts for OpenCV and ONNX Runtime.

    When num_threads <= 0 (auto), cap intra-op threads to avoid hyper-threading
    oversubscription and contention on small CNNs.
    """
    logical = os.cpu_count() or 4
    if num_threads > 0:
        n = num_threads
    else:
        # Sweet spot on laptop CPUs: physical-core range (min 2, max 6) avoids HT contention
        n = min(6, max(2, logical // 2))
    cv2.setNumThreads(min(n, 4))
    return n


def _session(path, num_threads):
    """Create an optimized CPU ONNX Runtime session using sequential execution."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    """Load detector and recogniser ONNX sessions once with shared thread policy."""
    n = set_threads(cfg["num_threads"])
    det_session = _session(cfg["models"]["detector"], n)
    rec_session = _session(cfg["models"]["recognizer"], min(n, 4))
    detector = Detector(det_session, cfg["det_input_size"], cfg["det_conf"])
    embedder = Embedder(rec_session)
    return detector, embedder
