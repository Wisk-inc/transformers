"""One real run against YouTube, on a Creative Commons video (Blender's Big Buck Bunny, CC BY 3.0).
Not part of the offline tests: it needs the network.   python tests/live_check.py [VIDEO_ID]"""

import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import server  # noqa: E402

video = sys.argv[1] if len(sys.argv) > 1 else "aqz-KE-bpKQ"
cache = tempfile.mkdtemp(prefix="dubdeck-live-")
httpd = server.serve("127.0.0.1", 0, cache, 200)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
port = httpd.server_address[1]
print("backend:", server.Handler.status_note)


def get(path, headers=None, read=True):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    conn.request("GET", path, headers=headers or {})
    reply = conn.getresponse()
    return reply, (reply.read() if read else conn)


started = time.time()
reply, body = get("/api/resolve?q=" + urllib.parse.quote("https://www.youtube.com/watch?v=" + video))
found = json.loads(body)
print(f"resolve: {reply.status} in {time.time() - started:.1f} s ->", json.dumps(found)[:300])
assert reply.status == 200 and found["items"][0]["id"] == video

for fmt in ("opus", "m4a"):
    started = time.time()
    reply, body = get(f"/api/stream?id={video}&fmt={fmt}", {"Range": "bytes=0-199999"})
    first = time.time() - started
    total = int(reply.getheader("Content-Range").rsplit("/", 1)[1])
    print(f"{fmt}: first 200 kB in {first:.1f} s, status {reply.status}, type {reply.getheader('Content-Type')}, whole file {total / 1e6:.2f} MB")
    assert reply.status == 206 and len(body) == 200000
    state = json.loads(get(f"/api/status?id={video}&fmt={fmt}")[1])
    print("   status right after:", state)
    reply, tail = get(f"/api/stream?id={video}&fmt={fmt}", {"Range": f"bytes={total - 50000}-"})
    print(f"   last 50 kB (a seek to the end) after {time.time() - started:.1f} s in all: {reply.status}, {len(tail)} bytes")
    reply, whole = get(f"/api/stream?id={video}&fmt={fmt}")
    assert len(whole) == total and whole[:200000] == body and whole[-50000:] == tail
    path = [os.path.join(cache, n) for n in os.listdir(cache) if n.startswith(video + "." + fmt) and not n.endswith(".json")][0]
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,format_name:stream=codec_name,sample_rate,channels",
                            "-of", "json", path], capture_output=True, text=True)  # fmt: skip
    info = json.loads(probe.stdout)
    print("   file:", os.path.basename(path), info["format"]["format_name"].split(",")[0], info["streams"][0]["codec_name"],
          info["streams"][0]["sample_rate"], "Hz,", f"{float(info['format']['duration']):.0f} s")  # fmt: skip

reply, body = get("/api/resolve?q=" + urllib.parse.quote("blender open movie"))
found = json.loads(body)
print(f"search: {reply.status}, {len(found.get('items', []))} results, first:", (found.get("items") or [{}])[0].get("title"))
httpd.shutdown()
print("cache used:", sum(os.path.getsize(os.path.join(cache, n)) for n in os.listdir(cache)) // 1024, "kB in", cache)
