"""Local-only HTTP server supporting the byte ranges used by the PMTiles reader."""

import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory="web/site", **kwargs)

    def do_GET(self) -> None:
        byte_range = self.headers.get("Range")
        if not byte_range or self.path.split("?")[0] != "/survey.pmtiles":
            return super().do_GET()
        path = Path("web/site/survey.pmtiles")
        if not path.is_file():
            self.send_error(404)
            return
        length = path.stat().st_size
        parts = re.fullmatch(r"bytes=([0-9]+)-([0-9]*)", byte_range)
        if not parts:
            self.send_error(416)
            return
        start = int(parts[1])
        stop = min(int(parts[2]) + 1 if parts[2] else length, length)
        if start >= stop:
            self.send_error(416)
            return
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{length}")
        self.send_header("Content-Length", str(stop - start))
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            self.wfile.write(f.read(stop - start))


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8017), Handler) as server:
        server.serve_forever()
