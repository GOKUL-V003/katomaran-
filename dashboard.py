"""Optional zero-dependency web dashboard for running the visitor counter and viewing results.

    python dashboard.py --out out/ --port 8080
"""
import argparse
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
OUTPUT_ITEMS = (
    "events.jsonl",
    "events.log",
    "visitors.db",
    "visitors.db-wal",
    "visitors.db-shm",
    "visitors.db-journal",
    "metrics.json",
    "metrics.json.tmp",
    "scorecard.json",
    "logs",
)


def clear_out_dir(out_dir: Path):
    for name in OUTPUT_ITEMS:
        p = out_dir / name
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            try:
                p.unlink()
            except OSError:
                pass


class RunnerState:
    """Manages background `run.py` execution triggered from the dashboard."""

    def __init__(self, out_dir: Path, config_path: Path):
        self.out_dir = out_dir.resolve()
        self.config_path = config_path.resolve()
        self.uploads_dir = (HERE / "data" / "uploads").resolve()
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.proc = None
        self.status = "idle"  # idle | running | completed | error
        self.source_name = ""
        self.message = ""

    def start_run(self, source: str, reset_db: bool = True):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return False, "A run is already in progress."
            if reset_db:
                clear_out_dir(self.out_dir)
            self.out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                str(HERE / "run.py"),
                "--source",
                source,
                "--config",
                str(self.config_path),
                "--out",
                str(self.out_dir),
            ]
            self.proc = subprocess.Popen(
                cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            self.status = "running"
            self.source_name = Path(source).name if "://" not in source else source
            self.message = f"Processing {self.source_name}..."
            threading.Thread(target=self._wait_proc, args=(self.proc,), daemon=True).start()
            return True, self.message

    def _wait_proc(self, proc):
        out, _ = proc.communicate()
        last_line = (out or "").strip().splitlines()[-1] if (out or "").strip() else ""
        with self.lock:
            if proc.returncode == 0:
                self.status = "completed"
                self.message = last_line or f"Finished {self.source_name}"
            else:
                self.status = "error"
                self.message = last_line or f"Exited with code {proc.returncode}"

    def snapshot(self):
        with self.lock:
            return {"status": self.status, "source": self.source_name, "message": self.message}


def read_dashboard_data(out_dir: Path, runner: RunnerState):
    db_path = out_dir / "visitors.db"
    visitors = 0
    events = []
    if db_path.exists():
        try:
            con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
            try:
                visitors = con.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
                rows = con.execute(
                    "SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at "
                    "FROM events ORDER BY id DESC LIMIT 100"
                ).fetchall()
                events = [
                    {
                        "face_id": r[0],
                        "event": r[1],
                        "video_time_s": round(float(r[2]), 2),
                        "bbox": [r[3], r[4], r[5], r[6]],
                        "crop": r[7],
                        "created_at": r[8] or "",
                    }
                    for r in rows
                ]
            finally:
                con.close()
        except sqlite3.Error:
            pass

    metrics = {}
    m_path = out_dir / "metrics.json"
    if m_path.exists():
        try:
            metrics = json.loads(m_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

    data_dir = HERE / "data"
    videos = []
    if data_dir.exists():
        for p in sorted(data_dir.rglob("*.mp4")):
            videos.append(p.relative_to(HERE).as_posix())

    return {
        "runner": runner.snapshot(),
        "visitors": visitors,
        "events_count": len(events),
        "events": events,
        "metrics": {
            "fps": metrics.get("fps"),
            "latency_ms_p50": metrics.get("latency_ms_p50"),
            "frames_processed": metrics.get("frames_processed"),
        },
        "videos": videos,
    }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Visitor Counter</title>
<style>
  * { box-sizing: border-box; }
  body {
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    margin: 0;
    padding: 2rem;
    background: #f5f5f5;
    color: #1f2937;
  }
  .container { max-width: 1120px; margin: 0 auto; }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
    margin-bottom: 1.5rem;
  }
  h1 { margin: 0; font-size: 1.5rem; font-weight: 700; color: #111827; }
  .subtitle { font-size: 0.875rem; color: #6b7280; margin-top: 0.2rem; }
  .panel {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 1.25rem;
    margin-bottom: 1.5rem;
  }
  .panel-title {
    font-size: 0.85rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #4b5563;
    margin: 0 0 0.9rem 0;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    align-items: center;
  }
  input[type="file"], select, input[type="text"] {
    background: #f9fafb;
    border: 1px solid #d1d5db;
    border-radius: 8px;
    padding: 0.55rem 0.75rem;
    font-size: 0.9rem;
    color: #111827;
  }
  select, input[type="text"] { min-width: 240px; }
  button {
    background: #000000;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.15rem;
    font-size: 0.9rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity 0.15s ease;
  }
  button:hover { opacity: 0.85; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  label.checkbox {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.875rem;
    color: #4b5563;
  }
  .status-bar {
    margin-top: 0.85rem;
    padding: 0.6rem 0.85rem;
    border-radius: 8px;
    background: #f3f4f6;
    border: 1px solid #e5e7eb;
    font-size: 0.875rem;
    color: #374151;
    display: none;
  }
  .status-bar.visible { display: block; }
  .cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
  }
  .card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    padding: 1rem 1.25rem;
    border-radius: 10px;
  }
  .card .label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .card .val {
    font-size: 1.75rem;
    font-weight: 700;
    color: #111827;
    margin-top: 0.25rem;
  }
  .table-wrap {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    overflow: hidden;
  }
  table { width: 100%; border-collapse: collapse; }
  th, td {
    padding: 0.7rem 0.95rem;
    text-align: left;
    border-bottom: 1px solid #e5e7eb;
    font-size: 0.9rem;
  }
  th {
    background: #f9fafb;
    color: #4b5563;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  tr:last-child td { border-bottom: none; }
  img {
    width: 48px;
    height: 48px;
    object-fit: cover;
    border-radius: 6px;
    background: #e5e7eb;
    border: 1px solid #d1d5db;
    display: block;
  }
  .badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: #f3f4f6;
    color: #1f2937;
    border: 1px solid #d1d5db;
  }
  .badge.entry { background: #ffffff; color: #111827; border-color: #9ca3af; }
  .badge.exit { background: #e5e7eb; color: #374151; border-color: #d1d5db; }
  .empty { text-align: center; color: #6b7280; padding: 2rem; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Visitor Counter</h1>
      <div class="subtitle">Upload a new video or select an existing source to count unique visitors</div>
    </div>
  </header>

  <section class="panel">
    <h2 class="panel-title">Run Video Analysis</h2>
    <div class="controls" style="margin-bottom: 0.75rem;">
      <input type="file" id="fileInput" accept="video/*"/>
      <button id="uploadBtn" onclick="uploadAndRun()">Upload &amp; Count</button>
    </div>
    <div class="controls">
      <select id="videoSelect"><option value="">Select existing video in data/...</option></select>
      <button id="runSelectedBtn" onclick="runSelected()">Run Selected</button>
      <label class="checkbox">
        <input type="checkbox" id="continueCheck"/> Continue existing visitor IDs
      </label>
    </div>
    <div id="statusBar" class="status-bar"></div>
  </section>

  <section class="cards">
    <div class="card"><div class="label">Unique Visitors</div><div class="val" id="valVisitors">0</div></div>
    <div class="card"><div class="label">Events Logged</div><div class="val" id="valEvents">0</div></div>
    <div class="card"><div class="label">Throughput (FPS)</div><div class="val" id="valFps">—</div></div>
    <div class="card"><div class="label">p50 Latency (ms)</div><div class="val" id="valLatency">—</div></div>
    <div class="card"><div class="label">Frames Processed</div><div class="val" id="valFrames">—</div></div>
  </section>

  <section class="table-wrap">
    <table>
      <thead>
        <tr><th>Crop</th><th>Visitor</th><th>Event</th><th>Video Time</th><th>BBox</th><th>Timestamp</th></tr>
      </thead>
      <tbody id="eventsBody">
        <tr><td colspan="6" class="empty">No events yet.</td></tr>
      </tbody>
    </table>
  </section>
</div>

<script>
let lastVideosKey = "";

function setBusy(busy) {
  document.getElementById("uploadBtn").disabled = busy;
  document.getElementById("runSelectedBtn").disabled = busy;
}

function showStatus(msg) {
  const bar = document.getElementById("statusBar");
  if (msg) {
    bar.textContent = msg;
    bar.classList.add("visible");
  } else {
    bar.classList.remove("visible");
  }
}

async function uploadAndRun() {
  const fileInput = document.getElementById("fileInput");
  const file = fileInput.files[0];
  if (!file) {
    showStatus("Please choose a video file first.");
    return;
  }
  setBusy(true);
  showStatus("Uploading " + file.name + "...");
  try {
    const reset = !document.getElementById("continueCheck").checked;
    const res = await fetch("/api/upload?reset=" + (reset ? "1" : "0"), {
      method: "POST",
      headers: { "X-Filename": file.name },
      body: file,
    });
    const data = await res.json();
    if (!res.ok) {
      showStatus("Error: " + (data.error || res.statusText));
      setBusy(false);
      return;
    }
    showStatus(data.message || "Processing...");
    await refreshStatus();
  } catch (err) {
    showStatus("Upload failed: " + err.message);
    setBusy(false);
  }
}

async function runSelected() {
  const src = document.getElementById("videoSelect").value;
  if (!src) {
    showStatus("Please select a video from the list.");
    return;
  }
  setBusy(true);
  showStatus("Starting " + src + "...");
  try {
    const reset = !document.getElementById("continueCheck").checked;
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: src, reset: reset }),
    });
    const data = await res.json();
    if (!res.ok) {
      showStatus("Error: " + (data.error || res.statusText));
      setBusy(false);
      return;
    }
    showStatus(data.message || "Processing...");
    await refreshStatus();
  } catch (err) {
    showStatus("Failed to start run: " + err.message);
    setBusy(false);
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();

    document.getElementById("valVisitors").textContent = data.visitors;
    document.getElementById("valEvents").textContent = data.events_count;
    document.getElementById("valFps").textContent = data.metrics.fps ?? "—";
    document.getElementById("valLatency").textContent = data.metrics.latency_ms_p50 ?? "—";
    document.getElementById("valFrames").textContent = data.metrics.frames_processed ?? "—";

    const vKey = data.videos.join("|");
    if (vKey !== lastVideosKey) {
      lastVideosKey = vKey;
      const sel = document.getElementById("videoSelect");
      const current = sel.value;
      sel.innerHTML = '<option value="">Select existing video in data/...</option>' +
        data.videos.map(v => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("");
      if (current) sel.value = current;
    }

    const r = data.runner;
    setBusy(r.status === "running");
    if (r.message) showStatus(r.message);

    const tbody = document.getElementById("eventsBody");
    if (!data.events.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="empty">No events yet.</td></tr>';
    } else {
      tbody.innerHTML = data.events.map(e => {
        const cls = e.event === "entry" ? "entry" : "exit";
        const crop = escapeHtml(e.crop);
        return `<tr>
          <td><img src="/${crop}" alt="face ${e.face_id}" loading="lazy"/></td>
          <td><strong>#${e.face_id}</strong></td>
          <td><span class="badge ${cls}">${escapeHtml(e.event.toUpperCase())}</span></td>
          <td>${Number(e.video_time_s).toFixed(2)}s</td>
          <td>[${e.bbox.join(", ")}]</td>
          <td>${escapeHtml(e.created_at)}</td>
        </tr>`;
      }).join("");
    }
  } catch (err) {
    // ignore transient poll errors
  }
}

refreshStatus();
setInterval(refreshStatus, 1500);
</script>
</body>
</html>
"""


def make_handler(out_dir: Path, runner: RunnerState):
    out_resolved = out_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            req = unquote(self.path.split("?", 1)[0])
            if req in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if req == "/api/status":
                self._send_json(200, read_dashboard_data(out_resolved, runner))
                return

            target = (out_resolved / req.lstrip("/")).resolve()
            if not str(target).startswith(str(out_resolved)) or not target.is_file():
                self.send_error(404)
                return
            ctype = "image/jpeg" if target.suffix.lower() in (".jpg", ".jpeg") else "application/octet-stream"
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            path_only, _, query = self.path.partition("?")
            if path_only == "/api/upload":
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    self._send_json(400, {"error": "Empty upload body"})
                    return
                raw_name = unquote(self.headers.get("X-Filename", "upload.mp4"))
                safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name).name) or "upload.mp4"
                dest = runner.uploads_dir / safe_name
                remaining = length
                with open(dest, "wb") as f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)
                reset = "reset=0" not in query
                ok, msg = runner.start_run(str(dest), reset_db=reset)
                self._send_json(200 if ok else 409, {"ok": ok, "message": msg})
                return

            if path_only == "/api/run":
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(body.decode("utf-8"))
                except json.JSONDecodeError:
                    self._send_json(400, {"error": "Invalid JSON"})
                    return
                src = str(payload.get("source", "")).strip()
                if not src:
                    self._send_json(400, {"error": "Missing source"})
                    return
                if "://" not in src:
                    cand = (HERE / src).resolve()
                    if not cand.is_file():
                        self._send_json(404, {"error": f"File not found: {src}"})
                        return
                    src = str(cand)
                ok, msg = runner.start_run(src, reset_db=bool(payload.get("reset", True)))
                self._send_json(200 if ok else 409, {"ok": ok, "message": msg})
                return

            self.send_error(404)

        def log_message(self, format, *args):
            return

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="out", help="output directory written by run.py")
    ap.add_argument("--config", default="config.json", help="pipeline config file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    out_dir = Path(args.out)
    runner = RunnerState(out_dir, Path(args.config))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(out_dir, runner))
    print(f"Serving visitor dashboard for {args.out} at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
