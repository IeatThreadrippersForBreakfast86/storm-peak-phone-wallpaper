#!/usr/bin/env python3
"""Tiny local preview server for the wallpaper page.

Python's stock ``http.server`` ignores Range requests. Browsers can then lose
the media pipeline when a video loops, pauses, or resumes through a proxy.
This server answers Range requests with 206 Partial Content and is otherwise
a normal static file server rooted at the repository.
"""

from __future__ import annotations

import argparse
import os
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
CHUNK = 64 * 1024


class PreviewHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        self._serve(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802
        self._serve(send_body=False)

    def _serve(self, send_body: bool) -> None:
        path = self.translate_path(urlsplit(self.path).path)
        if os.path.isdir(path):
            if send_body:
                super().do_GET()
            else:
                super().do_HEAD()
            return
        if not os.path.isfile(path):
            self.send_error(404, "File not found")
            return

        size = os.path.getsize(path)
        start, end = 0, size - 1
        partial = False
        unsatisfiable = False
        range_header = self.headers.get("Range")
        if range_header:
            match = RANGE_RE.match(range_header.strip())
            if not match:
                unsatisfiable = True
            else:
                first, last = match.groups()
                if first == "" and last == "":
                    unsatisfiable = True
                elif first == "":
                    suffix = int(last)
                    if suffix == 0:
                        unsatisfiable = True
                    else:
                        start = max(0, size - suffix)
                        end = size - 1
                        partial = True
                else:
                    start = int(first)
                    end = int(last) if last else size - 1
                    if start >= size or end < start:
                        unsatisfiable = True
                    else:
                        end = min(end, size - 1)
                        partial = True

        if unsatisfiable:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        length = end - start + 1
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", self.guess_type(path) or "application/octet-stream")
        self.send_header("Content-Length", str(length))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()

        if not send_body:
            return

        with open(path, "rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(CHUNK, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(chunk)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--bind", default="0.0.0.0")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.bind, args.port), PreviewHandler)
    print(f"Serving {ROOT} on http://{args.bind}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
