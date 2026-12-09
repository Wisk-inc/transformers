"""The helper's own logic, with a stand-in for yt-dlp (tests/fake_server.py): links, ranges, files that grow
while they are read, failures, the cache. Run: python -m pytest tests/test_server.py -q"""

import http.client
import json
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import server  # noqa: E402
from fake_server import Fake  # noqa: E402

DATA = bytes((i * 7 + (i >> 8)) % 251 for i in range(300_000))


@pytest.fixture()
def media(tmp_path):
    path = tmp_path / "song.webm"
    path.write_bytes(DATA)
    return str(path)


@pytest.fixture()
def run(tmp_path, media):
    started = []

    def start(cap_mb=50, **fake):
        backend = Fake(media, **fake)
        httpd = server.serve("127.0.0.1", 0, str(tmp_path / "cache"), cap_mb, backend=backend, note={"youtube": True})
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        started.append(httpd)
        return httpd, backend

    yield start
    for httpd in started:
        httpd.shutdown()
        httpd.server_close()


def get(httpd, path, headers=None, host=None):
    port = httpd.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    conn.request("GET", path, headers=dict(headers or {}, Host=host or f"127.0.0.1:{port}"))
    reply = conn.getresponse()
    try:
        body = reply.read()
    except http.client.IncompleteRead as short:
        body = short.partial
    conn.close()
    return reply, body


@pytest.mark.parametrize(
    "text, want",
    [
        ("https://www.youtube.com/watch?v=aqz-KE-bpKQ", ("video", "aqz-KE-bpKQ", None)),
        ("youtu.be/aqz-KE-bpKQ?si=abc", ("video", "aqz-KE-bpKQ", None)),
        ("https://m.youtube.com/watch?v=aqz-KE-bpKQ&list=PL1234567890abc&index=3", ("video", "aqz-KE-bpKQ", "PL1234567890abc")),
        ("https://music.youtube.com/watch?v=aqz-KE-bpKQ&feature=share", ("video", "aqz-KE-bpKQ", None)),
        ("https://www.youtube.com/shorts/aqz-KE-bpKQ", ("video", "aqz-KE-bpKQ", None)),
        ("https://www.youtube.com/live/aqz-KE-bpKQ?t=5", ("video", "aqz-KE-bpKQ", None)),
        ("https://www.youtube.com/embed/aqz-KE-bpKQ", ("video", "aqz-KE-bpKQ", None)),
        ("https://www.youtube.com/playlist?list=PL1234567890abc", ("list", "https://www.youtube.com/playlist?list=PL1234567890abc", 500)),
        ("https://www.youtube.com/watch?list=RDaqz-KE-bpKQ", ("list", "https://www.youtube.com/playlist?list=RDaqz-KE-bpKQ", 50)),
        ("https://www.youtube.com/@BlenderOfficial", ("list", "https://www.youtube.com/@BlenderOfficial/videos", 100)),
        ("  dancehall riddim 2026  ", ("search", "dancehall riddim 2026")),
        ("aqz-KE-bpKQ", ("search", "aqz-KE-bpKQ")),
    ],
)
def test_parse(text, want):
    assert server.parse(text) == want


@pytest.mark.parametrize("text", ["", "https://vimeo.com/123", "https://evil.example/watch?v=aqz-KE-bpKQ", "https://www.youtube.com/feed/trending",
                                  "file:///etc/passwd", "https://youtube.com.evil.example/watch?v=aqz-KE-bpKQ"])  # fmt: skip
def test_parse_refuses(text):
    with pytest.raises(server.Problem):
        server.parse(text)


def test_byte_range():
    assert server.byte_range(None, 100) == (0, 99)
    assert server.byte_range("bytes=0-", 100) == (0, 99)
    assert server.byte_range("bytes=10-19", 100) == (10, 19)
    assert server.byte_range("bytes=90-500", 100) == (90, 99)
    assert server.byte_range("bytes=-10", 100) == (90, 99)
    assert server.byte_range("bytes=100-", 100) is None
    assert server.byte_range("bytes=50-40", 100) is None
    assert server.byte_range("nonsense", 100) == (0, 99)


def test_plain_errors():
    assert "private" in server.plain(RuntimeError("ERROR: [youtube] abc: Private video. Sign in")).lower()
    assert "bot check" in server.plain(RuntimeError("ERROR: [youtube] aqz-KE-bpKQ: Sign in to confirm you’re not a bot"))
    assert "pip install" in server.plain(RuntimeError("ERROR: [youtube] x: Requested format is not available"))
    assert "internet" in server.plain(RuntimeError("ERROR: Unable to download webpage: <urlopen error timed out>"))
    assert "refused" in server.plain(RuntimeError("ERROR: unable to download video data: HTTP Error 403: Forbidden"))
    assert server.plain(RuntimeError("\x1b[0;31mERROR:\x1b[0m [youtube] aqz-KE-bpKQ: Something odd")) == "Something odd"


def test_page_and_ping(run):
    httpd, _ = run()
    reply, body = get(httpd, "/")
    assert reply.status == 200 and b"<!doctype html>" in body[:20] and b"DubDeck" in body
    assert b'<script src="engine.js">' not in body and b"class Engine" in body and b"renderQueue" in body  # one file
    reply, body = get(httpd, "/worklet.js")
    assert reply.status == 200 and b"registerProcessor" in body and "javascript" in reply.getheader("Content-Type")
    reply, body = get(httpd, "/api/ping")
    assert json.loads(body)["app"] == "dubdeck" and json.loads(body)["youtube"] is True
    assert get(httpd, "/nothing")[0].status == 404


def test_other_sites_cannot_reach_it(run):
    httpd, _ = run()
    reply, body = get(httpd, "/api/ping", host="evil.example")
    assert reply.status == 403
    reply, _ = get(httpd, "/api/ping", host=f"localhost:{httpd.server_address[1]}")
    assert reply.status == 200
    assert get(httpd, "/api/ping")[0].getheader("Access-Control-Allow-Origin") is None


def test_resolve(run):
    httpd, _ = run()
    reply, body = get(httpd, "/api/resolve?q=https%3A%2F%2Fyoutu.be%2Faaaaaaaa001")
    out = json.loads(body)
    assert reply.status == 200 and out["kind"] == "video" and out["items"][0]["id"] == "aaaaaaaa001"
    assert out["items"][0]["duration"] == 12.0 and out["items"][0]["thumb"].endswith("/aaaaaaaa001/mqdefault.jpg")
    out = json.loads(get(httpd, "/api/resolve?q=https%3A%2F%2Fwww.youtube.com%2Fwatch%3Fv%3Daaaaaaaa001%26list%3DPL1234567890abc")[1])
    assert out["playlist"].endswith("list=PL1234567890abc")
    out = json.loads(get(httpd, "/api/resolve?q=https%3A%2F%2Fwww.youtube.com%2Fplaylist%3Flist%3DPL1234567890abc")[1])
    assert out["kind"] == "list" and out["title"] == "Test Riddims" and [t["id"] for t in out["items"]] == ["list0000001", "list0000002", "list0000003"]
    out = json.loads(get(httpd, "/api/resolve?q=some+words")[1])
    assert out["kind"] == "search" and len(out["items"]) == 4
    reply, body = get(httpd, "/api/resolve?q=https%3A%2F%2Fyoutu.be%2Fbad00000001")
    assert reply.status == 502 and "private" in json.loads(body)["error"].lower()
    reply, body = get(httpd, "/api/resolve?q=https%3A%2F%2Fyoutu.be%2Flive0000001")
    assert reply.status == 400 and "Live" in json.loads(body)["error"]
    reply, body = get(httpd, "/api/resolve?q=https%3A%2F%2Fvimeo.com%2F1")
    assert reply.status == 400 and "YouTube" in json.loads(body)["error"]


def test_stream_while_it_downloads(run):
    httpd, backend = run(chunk=10_000, pause=0.02)  # 30 chunks, 0.6 s in all
    started = time.time()
    reply, body = get(httpd, "/api/stream?id=aaaaaaaa001&fmt=opus")
    assert reply.status == 200 and body == DATA and reply.getheader("Content-Type") == "audio/webm"
    assert reply.getheader("Accept-Ranges") == "bytes" and int(reply.getheader("Content-Length")) == len(DATA)
    assert time.time() - started > 0.4  # it was read as it came in, not after
    # a second read comes from the finished file, at once, without another download
    started = time.time()
    reply, body = get(httpd, "/api/stream?id=aaaaaaaa001&fmt=opus", {"Range": "bytes=1000-1999"})
    assert reply.status == 206 and body == DATA[1000:2000] and reply.getheader("Content-Range") == f"bytes 1000-1999/{len(DATA)}"
    assert time.time() - started < 0.3 and backend.downloads == 1


def test_range_ahead_of_the_download_waits_for_it(run):
    httpd, _ = run(chunk=10_000, pause=0.02)
    reply, body = get(httpd, "/api/stream?id=aaaaaaaa002&fmt=opus", {"Range": "bytes=250000-"})
    assert reply.status == 206 and body == DATA[250000:]
    reply, body = get(httpd, "/api/stream?id=aaaaaaaa002&fmt=opus", {"Range": "bytes=-500"})
    assert reply.status == 206 and body == DATA[-500:]
    reply, _ = get(httpd, "/api/stream?id=aaaaaaaa002&fmt=opus", {"Range": f"bytes={len(DATA)}-"})
    assert reply.status == 416


def test_many_readers_at_once(run):
    httpd, backend = run(chunk=10_000, pause=0.01)
    got = {}

    def read(name, headers):
        got[name] = get(httpd, "/api/stream?id=aaaaaaaa003&fmt=opus", headers)[1]

    threads = [threading.Thread(target=read, args=(i, {"Range": f"bytes={i * 50000}-"} if i else None)) for i in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert all(got[i] == DATA[i * 50000 :] for i in range(5)) and backend.downloads == 1


def test_file_known_only_at_the_end(run):
    httpd, _ = run(chunk=30_000, pause=0.02, growing=False)
    reply, body = get(httpd, "/api/stream?id=aaaaaaaa004&fmt=m4a", {"Range": "bytes=0-"})
    assert reply.status == 206 and body == DATA


def test_failures(run):
    httpd, backend = run(chunk=10_000, pause=0.01)
    reply, body = get(httpd, "/api/stream?id=bad00000001&fmt=opus")
    assert reply.status == 502 and "private" in json.loads(body)["error"].lower()
    assert json.loads(get(httpd, "/api/status?id=bad00000001&fmt=opus")[1])["state"] == "error"
    # a download that dies half way: the reader gets what there was, and the status says why
    reply, body = get(httpd, "/api/stream?id=cut00000001&fmt=opus")
    assert reply.status == 200 and 0 < len(body) < len(DATA) and DATA.startswith(body)
    state = json.loads(get(httpd, "/api/status?id=cut00000001&fmt=opus")[1])
    assert state["state"] == "error" and "internet" in state["error"].lower()
    assert not [n for n in os.listdir(httpd.RequestHandlerClass.tube.cache) if n.startswith("cut")]  # nothing half done is kept
    # asking again straight away gets the same answer without another try (a browser re-asks many times) ...
    before = backend.downloads
    reply, body = get(httpd, "/api/stream?id=cut00000001&fmt=opus")
    assert reply.status == 502 and "internet" in json.loads(body)["error"].lower() and backend.downloads == before
    # ... and once it has been left alone for a while, it is tried again
    httpd.RequestHandlerClass.tube.retry_after = 0
    get(httpd, "/api/stream?id=cut00000001&fmt=opus")
    assert backend.downloads == before + 1
    assert get(httpd, "/api/stream?id=notanid&fmt=opus")[0].status == 400
    assert get(httpd, "/api/stream?id=aaaaaaaa001&fmt=flac")[0].status == 400


def test_prefetch_and_status(run):
    httpd, backend = run(chunk=10_000, pause=0.01)
    assert json.loads(get(httpd, "/api/status?id=aaaaaaaa005&fmt=opus")[1]) == {"state": "none"}
    assert json.loads(get(httpd, "/api/prefetch?id=aaaaaaaa005&fmt=opus")[1]) == {"ok": True}
    for _ in range(100):
        state = json.loads(get(httpd, "/api/status?id=aaaaaaaa005&fmt=opus")[1])
        if state["state"] == "ready":
            break
        assert state["state"] == "loading"
        time.sleep(0.02)
    assert state == {"state": "ready", "got": len(DATA), "total": len(DATA)}
    assert get(httpd, "/api/stream?id=aaaaaaaa005&fmt=opus")[1] == DATA and backend.downloads == 1


def test_cache_survives_a_restart_and_drops_leftovers(tmp_path, media):
    cache = str(tmp_path / "cache")
    first = server.Tube(Fake(media, pause=0), cache)
    job = first.job("aaaaaaaa006", "opus")
    assert job.wait_known(5)
    for _ in range(200):
        if os.path.exists(os.path.join(cache, "aaaaaaaa006.opus.json")):
            break
        time.sleep(0.01)
    with open(os.path.join(cache, "halfdone000.opus.webm"), "wb") as handle:
        handle.write(b"partial")
    backend = Fake(media, pause=0)
    second = server.Tube(backend, cache)
    assert not os.path.exists(os.path.join(cache, "halfdone000.opus.webm"))
    again = second.job("aaaaaaaa006", "opus")
    assert again.done and again.total == len(DATA) and backend.downloads == 0
    with open(again.path, "rb") as handle:
        assert handle.read() == DATA


def test_cache_keeps_under_its_cap(tmp_path, media):
    cache = str(tmp_path / "cache")
    tube = server.Tube(Fake(media, pause=0), cache, cap_mb=1)  # room for three files of 300 kB
    for i in range(6):
        job = tube.job(f"aaaaaaaa1{i:02d}", "opus")
        for _ in range(500):
            if job.done or job.error:
                break
            time.sleep(0.01)
        assert job.done, job.error
        job.used -= 60  # as if it had not been played for a minute
    files = [n for n in os.listdir(cache) if n.endswith(".webm")]
    assert 1 <= len(files) <= 3 and sum(os.path.getsize(os.path.join(cache, n)) for n in files) <= 2**20
    assert "aaaaaaaa105.opus.webm" in files and "aaaaaaaa100.opus.webm" not in files


def test_too_big_for_the_cache(tmp_path, media):
    tube = server.Tube(Fake(media, pause=0), str(tmp_path / "cache"), cap_mb=0)
    job = tube.job("aaaaaaaa007", "opus")
    assert job.wait_known(5) and "more than the cache holds" in job.error


def test_compose():
    html = 'a<script src="engine.js"></script>b<script src="app.js"></script>c'
    out = server.compose(html, {"engine.js": "let x = '</script>';", "app.js": "go()"})
    assert out == "a<script>\nlet x = '<\\/script>';\n</script>b<script>\ngo()\n</script>c"
    with pytest.raises(ValueError):
        server.compose("nothing", {"engine.js": ""})
