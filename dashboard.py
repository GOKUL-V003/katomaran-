"""Optional zero-dependency web dashboard for viewing visitor counter outputs.

    python dashboard.py --out out/ --port 8080
"""
import argparse
import html
import json
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote


def build_html(out_dir: Path) -> str:
    db_path = out_dir / "visitors.db"
    visitors = 0
    events = []
    if db_path.exists():
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            visitors = con.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
            events = con.execute(
                "SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at "
                "FROM events ORDER BY id DESC LIMIT 100"
            ).fetchall()
        finally:
            con.close()

    metrics = {}
    m_path = out_dir / "metrics.json"
    if m_path.exists():
        try:
            metrics = json.loads(m_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    rows_html = []
    for fid, ev, vt, x1, y1, x2, y2, crop, ts in events:
        badge_cls = "entry" if ev == "entry" else "exit"
        safe_crop = html.escape(crop)
        rows_html.append(
            f"<tr>"
            f"<td><img src='/{safe_crop}' alt='face {fid}' loading='lazy'/></td>"
            f"<td><strong>#{fid}</strong></td>"
            f"<td><span class='badge {badge_cls}'>{html.escape(ev.upper())}</span></td>"
            f"<td>{vt:.2f}s</td>"
            f"<td>[{x1}, {y1}, {x2}, {y2}]</td>"
            f"<td>{html.escape(ts or '')}</td>"
            f"</tr>"
        )

    fps = metrics.get("fps", "—")
    p50 = metrics.get("latency_ms_p50", "—")
    frames = metrics.get("frames_processed", "—")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta http-equiv="refresh" content="3"/>
<title>Visitor Counter Dashboard</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; }}
  h1 {{ margin-top: 0; font-size: 1.5rem; }}
  .cards {{ display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.5rem; }}
  .card {{ background: #1e293b; padding: 1rem 1.25rem; border-radius: 10px; min-width: 150px; }}
  .card .label {{ font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; }}
  .card .val {{ font-size: 1.6rem; font-weight: 700; margin-top: 0.25rem; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; }}
  th, td {{ padding: 0.65rem 0.9rem; text-align: left; border-bottom: 1px solid #334155; }}
  th {{ background: #0f172a; color: #94a3b8; font-size: 0.8rem; text-transform: uppercase; }}
  img {{ width: 52px; height: 52px; object-fit: cover; border-radius: 8px; background: #334155; }}
  .badge {{ padding: 0.2rem 0.55rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }}
  .badge.entry {{ background: #065f46; color: #6ee7b7; }}
  .badge.exit {{ background: #7c2d12; color: #fdba74; }}
</style>
</head>
<body>
  <h1>Visitor Counter Dashboard <small style="color:#94a3b8;font-weight:400;">({html.escape(str(out_dir))})</small></h1>
  <div class="cards">
    <div class="card"><div class="label">Unique Visitors</div><div class="val">{visitors}</div></div>
    <div class="card"><div class="label">Events Logged</div><div class="val">{len(events)}</div></div>
    <div class="card"><div class="label">Throughput (FPS)</div><div class="val">{fps}</div></div>
    <div class="card"><div class="label">p50 Latency (ms)</div><div class="val">{p50}</div></div>
    <div class="card"><div class="label">Frames Processed</div><div class="val">{frames}</div></div>
  </div>
  <table>
    <thead><tr><th>Crop</th><th>Visitor</th><th>Event</th><th>Video Time</th><th>BBox</th><th>Timestamp</th></tr></thead>
    <tbody>{''.join(rows_html) if rows_html else '<tr><td colspan="6">No events yet.</td></tr>'}</tbody>
  </table>
</body>
</html>"""


def make_handler(out_dir: Path):
    out_resolved = out_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            req = unquote(self.path.split("?", 1)[0])
            if req in ("/", "/index.html"):
                body = build_html(out_resolved).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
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

        def log_message(self, format, *args):
            return

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="out", help="output directory written by run.py")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(Path(args.out)))
    print(f"Serving visitor dashboard for {args.out} at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
