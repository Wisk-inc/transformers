"""The real yt-dlp download path (YtDlp.download and the growing file) against a slow local web server.
No YouTube involved: yt-dlp fetches a plain audio file. Skipped when yt-dlp is not installed."""

import http.client
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("yt_dlp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import server  # noqa: E402
from make_media import make  # noqa: E402


class Slow(BaseHTTPRequestHandler):
    """Sends song.webm 20 kB at a time, with Range support, so a download takes about a second."""

    data = b""
    announce_length = True

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        first, last, total = 0, len(self.data) - 1, len(self.data)
        spec = self.headers.get("Range")
        if spec:
            a, b = spec.replace("bytes=", "").split("-")
            first, last = int(a), min(int(b), last) if b else last
        self.send_response(206 if spec else 200)
        self.send_header("Content-Type", "audio/webm")
        if spec:
            self.send_header("Content-Range", f"bytes {first}-{last}/{total}")
        if self.announce_length or spec:
            self.send_header("Content-Length", str(last - first + 1))
        else:
            self.send_header("Connection", "close")
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        if self.command == "HEAD":
            return
        for at in range(first, last + 1, 20_000):
            self.wfile.write(self.data[at : min(at + 20_000, last + 1)])
            self.wfile.flush()
            time.sleep(0.04)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = make(str(tmp_path_factory.mktemp("media") / "song.webm"), 40)
    with open(path, "rb") as handle:
        Slow.data = handle.read()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/song.webm"
    httpd.shutdown()


class Local(server.YtDlp):
    """yt-dlp as the helper uses it, pointed at the local file instead of a YouTube page."""

    def __init__(self, url):
        super().__init__()
        self.url = url

    def video(self, video, fmt):
        from yt_dlp import YoutubeDL

        with YoutubeDL(self.options(format=server.FORMATS[fmt])) as ydl:
            info = ydl.extract_info(self.url, download=False)
        info["id"] = video
        if video.endswith("nosize"):
            info.pop("filesize", None)
        return info


def test_real_download_is_readable_while_it_comes_in(source, tmp_path):
    assert len(Slow.data) > 300_000
    tube = server.Tube(Local(source), str(tmp_path / "cache"))
    server.Handler.tube, server.Handler.status_note, server.Handler.allowed_hosts = tube, {"youtube": True}, None
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        for video in ("localfile01", "localnosize"):  # the second: yt-dlp gives no size, so the helper asks the server
            started = time.time()
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=60)
            conn.request("GET", f"/api/stream?id={video}&fmt=opus", headers={"Range": "bytes=0-"})
            reply = conn.getresponse()
            assert reply.status == 206 and int(reply.getheader("Content-Range").rsplit("/", 1)[1]) == len(Slow.data)
            assert reply.getheader("Content-Type") == "audio/webm"
            head = reply.read(50_000)
            first_bytes = time.time() - started
            job = tube.jobs[(video, "opus")]
            still_coming = not job.done
            rest = reply.read()
            whole = time.time() - started
            conn.close()
            assert head + rest == Slow.data
            assert still_coming and first_bytes < whole * 0.6, (first_bytes, whole)  # heard before the download was over
            assert job.done and job.path.endswith(f"{video}.opus.webm") and os.path.getsize(job.path) == len(Slow.data)
            assert os.path.exists(os.path.join(tube.cache, f"{video}.opus.json"))
    finally:
        httpd.shutdown()


def test_options_name_the_runtimes_found():
    backend = server.YtDlp()
    opts = backend.options(format="bestaudio")
    assert opts["quiet"] and opts["noplaylist"] and opts["format"] == "bestaudio"
    assert set(opts["js_runtimes"]) <= {"deno", "node", "bun", "quickjs"}
    assert opts["remote_components"] == ["ejs:github"]
