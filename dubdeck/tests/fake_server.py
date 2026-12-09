"""The real server with a stand-in for yt-dlp, for tests: no network, "videos" are a local file sent slowly.

    python tests/fake_server.py MEDIA.webm PORT CACHE_DIR
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import server  # noqa: E402


class Fake:
    version = "test"
    runtimes = {"node": {}}

    def __init__(self, media: str, chunk: int = 24000, pause: float = 0.03, growing: bool = True):
        with open(media, "rb") as handle:
            self.data = handle.read()
        self.ext = os.path.splitext(media)[1].lstrip(".")
        self.chunk, self.pause, self.growing = chunk, pause, growing
        self.downloads = 0

    def video(self, video: str, fmt: str) -> dict:
        if video.startswith("bad"):
            raise RuntimeError(f"ERROR: [youtube] {video}: Private video. Sign in if you've been granted access to this video")
        if video.startswith("live"):
            return {"id": video, "title": "A live stream", "is_live": True}
        return {"id": video, "title": f"Song {video[-3:]} <b>&</b>", "channel": "Test Channel", "duration": 12.0,
                "ext": self.ext, "protocol": "https", "filesize": len(self.data)}  # fmt: skip

    def entries(self, url: str, limit: int):
        if "ytsearch" in url:
            return "", [{"id": f"find{i:07d}", "title": f"Result {i}", "channel": "Found", "duration": 12} for i in range(4)]
        rows = [{"id": f"list{i:07d}", "title": f"List track {i}", "uploader": "Lister", "duration": 12} for i in range(1, 4)]
        return "Test Riddims", rows + [{"id": "gone0000000", "title": "[Private video]"}, None][:limit]

    def search(self, words: str, count: int):
        return self.entries(f"ytsearch{count}:{words}", count)[1]

    def download(self, info: dict, fmt: str, template: str, job) -> None:
        self.downloads += 1
        path = template.replace("%(id)s", info["id"]).replace("%(ext)s", self.ext)
        mime = server.MIME.get(self.ext, "application/octet-stream")
        if self.growing:
            job.begin(path, len(self.data), mime)
        with open(path, "wb") as out:
            for at in range(0, len(self.data), self.chunk):
                out.write(self.data[at : at + self.chunk])
                out.flush()
                if info["id"].startswith("cut") and at >= self.chunk:  # two chunks in, the connection drops
                    raise RuntimeError("ERROR: [download] Got error: The read operation timed out")
                time.sleep(self.pause)
        job.finish(path, mime)


if __name__ == "__main__":
    media, port, cache = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    httpd = server.serve("127.0.0.1", port, cache, 50, backend=Fake(media), note={"youtube": True, "ytdlp": "test", "runtime": "node"})
    print("ready", httpd.server_address[1], flush=True)
    httpd.serve_forever()
