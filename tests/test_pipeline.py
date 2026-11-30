"""Unit and crash-recovery tests for the visitor counter modules."""
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np

from vcount.align import ARCFACE_DST, face_quality, pre_quality, similarity_transform
from vcount.detector import Detection
from vcount.recognition import Gallery
from vcount.store import Store
from vcount.tracker import Tracker
from vcount.visits import Visits


def _svd_similarity_transform(src, dst):
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    u, sig, vt = np.linalg.svd(d.T @ s / len(src))
    e = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        e[1, 1] = -1
    r = u @ e @ vt
    scale = np.trace(np.diag(sig) @ e) / s.var(0).sum()
    t = mu_d - scale * r @ mu_s
    return np.hstack([scale * r, t[:, None]]).astype(np.float32)


def test_similarity_transform_matches_svd():
    rng = np.random.default_rng(42)
    for _ in range(20):
        theta = rng.uniform(-0.8, 0.8)
        scale = rng.uniform(0.5, 2.5)
        shift = rng.uniform(-50, 50, size=(1, 2))
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        src = (ARCFACE_DST @ rot.T) * scale + shift + rng.normal(0, 0.8, size=(5, 2))
        m_fast = similarity_transform(src, ARCFACE_DST)
        m_svd = _svd_similarity_transform(src, ARCFACE_DST)
        assert np.allclose(m_fast, m_svd, atol=1e-4)


def test_pre_quality_upper_bounds_face_quality():
    frame = np.full((200, 200, 3), 128, dtype=np.uint8)
    kps = ARCFACE_DST.copy() + np.array([40.0, 40.0], dtype=np.float32)
    det = Detection(np.array([40.0, 40.0, 140.0, 140.0], dtype=np.float32), 0.9, kps)
    aligned = np.zeros((112, 112, 3), dtype=np.uint8)
    assert face_quality(det, aligned) <= pre_quality(det) + 1e-6


def test_gallery_enforces_max_per_id_and_keeps_registration():
    g = Gallery(threshold=0.4, max_per_id=4)
    reg = np.zeros(512, dtype=np.float32)
    reg[0] = 1.0
    g.add(1, reg)
    for k in range(1, 15):
        v = np.zeros(512, dtype=np.float32)
        v[k] = 1.0
        g.add(1, v)
    assert g.count(1) == 4
    assert np.allclose(g.embs[1][0], reg)
    fid, sim = g.match(reg)
    assert fid == 1 and sim > 0.99


def test_tracker_and_visits_lifecycle():
    tr = Tracker(max_age_s=1.0)
    kps = np.zeros((5, 2), dtype=np.float32)
    d1 = Detection(np.array([10, 10, 60, 60], np.float32), 0.9, kps)
    matched, new, removed = tr.update([d1], 1.0)
    assert not matched and len(new) == 1 and not removed

    d1_moved = Detection(np.array([12, 12, 62, 62], np.float32), 0.9, kps)
    matched, new, removed = tr.update([d1_moved], 1.2)
    assert len(matched) == 1 and not new and not removed

    matched, new, removed = tr.update([], 2.5)
    assert len(removed) == 1

    visits = Visits(exit_grace_s=2.0)
    crop = np.zeros((32, 32, 3), dtype=np.uint8)
    ev_in = visits.seen(7, 1.0, d1.bbox, crop, 1.0, d1.bbox, crop)
    assert ev_in is not None and ev_in.event == "entry"
    assert visits.seen(7, 1.5, d1_moved.bbox, crop, 1.0, d1.bbox, crop) is None
    assert visits.expire(3.0) == []
    exits = visits.expire(4.0)
    assert len(exits) == 1 and exits[0].event == "exit" and exits[0].video_time_s == 1.5


def test_store_crash_recovery_reconciles_torn_jsonl_and_log(tmp_path):
    store = Store(tmp_path)
    emb = np.ones(512, dtype=np.float32) / np.sqrt(512.0)
    fid = store.add_face(emb, 1.0)
    crop = np.full((48, 48, 3), 200, dtype=np.uint8)
    from vcount.visits import Event

    ev = Event(fid, "entry", 1.25, np.array([10, 10, 50, 50]), crop)
    store.add_event(ev)
    # Simulate crash right after DB commit before jsonl/log flush:
    store.db.commit()
    crop_rel = store.db.execute("SELECT crop FROM events").fetchone()[0]
    assert cv2.imread(str(tmp_path / crop_rel)) is not None  # crop already atomically written!

    # Write a torn line to events.jsonl and close abruptly without flushing pending_lines/logs
    store.jsonl.write('{"face_id": 1, "event": "ent')
    store.jsonl.flush()
    store.db.close()
    store.jsonl.close()
    store.log.removeHandler(store._handler)
    store._handler.close()

    # Reopen Store -> should repair torn line, backfill jsonl and events.log
    reopened = Store(tmp_path)
    reopened.close()

    lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["face_id"] == fid and parsed["event"] == "entry"
    assert f"crop={parsed['crop']}" in (tmp_path / "events.log").read_text(encoding="utf-8")

    db = sqlite3.connect(tmp_path / "visitors.db")
    assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    db.close()
