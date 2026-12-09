#!/usr/bin/env python3
"""DubDeck: an audio FX player that runs on your own device.

    python dubdeck.py            then open the address it prints

The page does all the sound work in the browser (bass, beat boost, echo, reverb, 3D, loudness).
This program serves the page and, when you paste a YouTube link, fetches that video's audio with
yt-dlp so the page can play it. It listens on this device only, unless you pass --host.

Needs Python 3.9+. For YouTube links: pip install -U yt-dlp  and Node.js or Deno.
"""

from __future__ import annotations

import argparse
import atexit
import base64
import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "1.0.0"
EMBEDDED: dict[str, str] = {}  # the page and the worklet, put here by build.py for the one-file edition

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
LIST_ID = re.compile(r"^[A-Za-z0-9_-]{10,80}$")
HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be", "www.youtu.be",
         "youtube-nocookie.com", "www.youtube-nocookie.com"}  # fmt: skip
MIME = {"webm": "audio/webm", "m4a": "audio/mp4", "mp4": "audio/mp4", "opus": "audio/ogg", "ogg": "audio/ogg",
        "mp3": "audio/mpeg", "aac": "audio/aac", "wav": "audio/wav", "flac": "audio/flac"}  # fmt: skip
# what the browser can play: Chrome and Firefox take Opus in WebM (YouTube's best audio), Safari wants AAC
FORMATS = {
    "opus": "bestaudio[acodec^=opus][protocol^=http]/bestaudio[protocol^=http]/bestaudio/best",
    "m4a": "bestaudio[ext=m4a][protocol^=http]/bestaudio[ext=m4a]/bestaudio[protocol^=http]/bestaudio/best",
}
SKELETON = (
    '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
    "<style>:root{color-scheme:light;padding:env(safe-area-inset-top,0px) 0 env(safe-area-inset-bottom,0px)}"
    "body{margin:0;font:14px system-ui,sans-serif}img{max-width:100%}[hidden]{display:none!important}</style>"
    "</head><body>\n{{page}}\n</body></html>\n"
)


class Problem(Exception):
    """Something to tell the person at the page, in plain words."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ------------------------------------------------------------------------------------------ the page --
def asset(name: str) -> bytes:
    if name in EMBEDDED:
        return zlib.decompress(base64.b64decode(EMBEDDED[name]))
    with open(os.path.join(WEB, name), "rb") as handle:
        return handle.read()


def compose(html: str, scripts: dict[str, str]) -> str:
    """The page as one file: each <script src="name"></script> replaced by the script itself."""
    for name, source in scripts.items():
        tag = f'<script src="{name}"></script>'
        if tag not in html:
            raise ValueError(f"app.html has no {tag}")
        html = html.replace(tag, "<script>\n" + source.replace("</script", "<\\/script") + "\n</script>")
    return html


def page() -> bytes:
    if "page" in EMBEDDED:
        content = asset("page").decode()
    else:
        content = compose(asset("app.html").decode(), {n: asset(n).decode() for n in ("engine.js", "app.js")})
    return SKELETON.replace("{{page}}", content).encode()


# ------------------------------------------------------------------------------------------- YouTube --
def parse(query: str) -> tuple:
    """What was pasted: ("video", id, list or None), ("list", url, limit) or ("search", words)."""
    query = query.strip()
    if not query:
        raise Problem("Paste a YouTube link, or type what to search for.")
    looks_like_link = re.match(r"^(https?://)?([\w-]+\.)*(youtube\.com|youtu\.be|youtube-nocookie\.com)(/|\?|$)", query, re.I)
    if looks_like_link:
        url = urllib.parse.urlparse(query if "://" in query else "https://" + query)
        host = (url.hostname or "").lower()
        if host not in HOSTS:
            raise Problem("Only YouTube links work here. For other sound, add the audio file.")
        args, path = urllib.parse.parse_qs(url.query), url.path
        video = None
        if host.endswith("youtu.be"):
            video = path.strip("/").split("/")[0]
        elif path.rstrip("/") == "/watch":
            video = (args.get("v") or [None])[0]
        else:
            found = re.match(r"^/(?:shorts|embed|live|v)/([A-Za-z0-9_-]{11})", path)
            video = found.group(1) if found else None
        playlist = (args.get("list") or [None])[0]
        if playlist and not LIST_ID.match(playlist):
            playlist = None
        if video and VIDEO_ID.match(video):
            return ("video", video, playlist)
        if playlist:
            limit = 50 if playlist.startswith("RD") else 500  # a mix has no end
            return ("list", "https://www.youtube.com/playlist?list=" + playlist, limit)
        channel = re.match(r"^/(@[\w.%-]{1,80}|channel/[A-Za-z0-9_-]{10,40}|c/[\w.%-]{1,80}|user/[\w.%-]{1,80})", path)
        if channel:
            return ("list", "https://www.youtube.com/" + channel.group(1) + "/videos", 100)
        raise Problem("That YouTube link has no video or playlist in it.")
    if re.match(r"^[a-z][a-z0-9+.-]*://", query, re.I):
        raise Problem("Only YouTube links work here. For other sound, add the audio file.")
    return ("search", query[:200])


def item(entry: dict) -> dict | None:
    video = entry.get("id")
    if not video or not VIDEO_ID.match(str(video)):
        return None
    title = entry.get("title") or "Untitled"
    if title in ("[Private video]", "[Deleted video]"):
        return None
    duration = entry.get("duration")
    return {
        "id": video, "title": title, "artist": entry.get("channel") or entry.get("uploader") or "",
        "duration": float(duration) if isinstance(duration, (int, float)) else None,
        "thumb": f"https://i.ytimg.com/vi/{video}/mqdefault.jpg",
        "live": bool(entry.get("is_live")) or entry.get("live_status") == "is_live",
    }  # fmt: skip


def plain(error: Exception) -> str:
    """yt-dlp's error, shortened to what the person can act on."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(error))
    text = re.sub(r"^ERROR:\s*", "", text)
    text = re.sub(r"^\[[\w:+-]+\]\s*([A-Za-z0-9_-]{11}:\s*)?", "", text).strip()
    low = text.lower()
    if "not a bot" in low or "sign in to confirm" in low:
        return "YouTube asked this device to sign in before playing (its bot check). Wait a little, or switch network."
    if "private video" in low:
        return "This video is private."
    if "video unavailable" in low or "not available" in low and "format" not in low:
        return text.split(". ")[0][:160] + "."
    if "confirm your age" in low or "age-restricted" in low:
        return "This video is age-restricted, so YouTube will not give it without a sign-in."
    if "requested format" in low or "nsig" in low or "challenge" in low or "player" in low:
        return "YouTube changed something this copy of yt-dlp cannot read yet. Update it: pip install -U yt-dlp"
    if "403" in low or "forbidden" in low:
        return "YouTube refused to hand over the audio (403). It does that when the network changes part-way, on some VPNs, or when yt-dlp is out of date. Try again; if it keeps on: pip install -U yt-dlp"
    if "timed out" in low or "temporary failure" in low or "name resolution" in low or "connection" in low:
        return "No connection to YouTube. Check the internet on this device."
    return text[:220] or "YouTube did not give this video."


class YtDlp:
    """Everything that touches yt-dlp. Tests put a stand-in with the same four methods in its place."""

    def __init__(self):
        import yt_dlp  # noqa: F401  (raises ImportError when it is not installed)

        self.version = yt_dlp.version.__version__
        self.runtimes = {name: {"path": shutil.which(name)} for name in ("deno", "node", "bun", "quickjs") if shutil.which(name)}
        self.solver = importlib.util.find_spec("yt_dlp_ejs") is not None

    def options(self, **more) -> dict:
        opts = {
            "quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True, "socket_timeout": 20,
            "retries": 3, "extractor_retries": 2, "logger": _Silent(), "js_runtimes": self.runtimes,
        }  # fmt: skip
        # YouTube hands out a small JavaScript puzzle with every video. yt-dlp solves it with the runtime above and
        # its own solver script; when that script is not installed beside it (pip install yt-dlp-ejs), this lets
        # yt-dlp fetch the matching one from its own GitHub releases.
        opts["remote_components"] = ["ejs:github"]
        opts.update(more)
        return opts

    def video(self, video: str, fmt: str) -> dict:
        from yt_dlp import YoutubeDL

        with YoutubeDL(self.options(format=FORMATS[fmt])) as ydl:
            return ydl.extract_info("https://www.youtube.com/watch?v=" + video, download=False)

    def entries(self, url: str, limit: int) -> tuple[str, list]:
        from yt_dlp import YoutubeDL

        with YoutubeDL(self.options(extract_flat="in_playlist", playlistend=limit, noplaylist=False)) as ydl:
            info = ydl.extract_info(url, download=False) or {}
        return info.get("title") or "", [e for e in (info.get("entries") or []) if e]

    def search(self, words: str, count: int) -> list:
        return self.entries(f"ytsearch{count}:{words}", count)[1]

    def download(self, info: dict, fmt: str, template: str, job: "Job") -> None:
        """Fetch the audio of `info` to a file, telling `job` where and how big as soon as that is known."""
        from yt_dlp import YoutubeDL
        from yt_dlp.networking import Request

        opts = self.options(format=FORMATS[fmt], outtmpl=template, nopart=True, overwrites=True,
                            http_chunk_size=10 * 1024 * 1024, fragment_retries=5, postprocessors=[])  # fmt: skip
        with YoutubeDL(opts) as ydl:
            ext, protocol, total = info.get("ext") or "webm", info.get("protocol") or "", info.get("filesize")
            growing = protocol in ("https", "http")  # one file written front to back: playable while it comes in
            if growing and not total:
                try:
                    headers = dict(info.get("http_headers") or {}, Range="bytes=0-1")
                    with ydl.urlopen(Request(info["url"], headers=headers)) as reply:
                        total = int((reply.headers.get("Content-Range") or "").rsplit("/", 1)[-1])
                except Exception:
                    growing = False
            path = ydl.prepare_filename(info)
            if growing:
                job.begin(path, int(total), MIME.get(ext, "application/octet-stream"))
            done = ydl.process_ie_result(copy.deepcopy(info), download=True)
            wrote = [d.get("filepath") for d in (done.get("requested_downloads") or []) if d.get("filepath")]
            final = wrote[0] if wrote else path
            job.finish(final, MIME.get(os.path.splitext(final)[1].lstrip(".").lower(), "application/octet-stream"))


class _Silent:
    def debug(self, message):
        pass

    def info(self, message):
        pass

    def warning(self, message):
        pass

    def error(self, message):
        pass


class Job:
    """One video's audio on its way to a file. Readers can take bytes while the file is still growing."""

    def __init__(self, video: str, fmt: str):
        self.video, self.fmt = video, fmt
        self.cond = threading.Condition()
        self.path: str | None = None
        self.total: int | None = None
        self.mime = "application/octet-stream"
        self.done = False
        self.error: str | None = None
        self.failed_at = 0.0
        self.used = time.time()

    def begin(self, path: str, total: int, mime: str) -> None:
        with self.cond:
            self.path, self.total, self.mime = path, total, mime
            self.cond.notify_all()

    def finish(self, path: str, mime: str) -> None:
        with self.cond:
            self.path, self.mime, self.total, self.done = path, mime, os.path.getsize(path), True
            self.cond.notify_all()

    def fail(self, message: str) -> None:
        with self.cond:
            self.error, self.failed_at = message, time.time()
            self.cond.notify_all()

    def wait_known(self, seconds: float) -> bool:
        """Until the size is known (or it failed). False when that took too long."""
        deadline = time.time() + seconds
        with self.cond:
            while self.total is None and not self.error:
                left = deadline - time.time()
                if left <= 0:
                    return False
                self.cond.wait(min(left, 0.5))
        return True

    def available(self) -> int:
        if self.done:
            return self.total or 0
        try:
            return min(os.path.getsize(self.path), self.total or 0) if self.path else 0
        except OSError:
            return 0

    def state(self) -> dict:
        if self.error:
            return {"state": "error", "error": self.error}
        if self.done:
            return {"state": "ready", "got": self.total, "total": self.total}
        return {"state": "loading", "got": self.available(), "total": self.total}


class Tube:
    """Links to lists of tracks, and tracks to audio files kept in a cache folder with a size limit."""

    retry_after = 20.0  # seconds before a track that failed is tried again; a browser re-asks many times a second

    def __init__(self, backend, cache: str, cap_mb: int = 600):
        self.backend, self.cache, self.cap = backend, cache, cap_mb * 1024 * 1024
        self.lock = threading.Lock()
        self.jobs: dict[tuple, Job] = {}
        self.infos: dict[tuple, tuple] = {}
        self.slots = threading.Semaphore(3)
        os.makedirs(cache, exist_ok=True)
        self._load()

    # ---- what is already on disk from an earlier run
    def _load(self) -> None:
        notes = {n for n in os.listdir(self.cache) if n.endswith(".json")}
        kept = set()
        for note in notes:
            try:
                with open(os.path.join(self.cache, note)) as handle:
                    meta = json.load(handle)
                path = os.path.join(self.cache, meta["file"])
                if os.path.getsize(path) != meta["total"]:
                    raise ValueError("size")
                job = Job(meta["video"], meta["fmt"])
                job.path, job.total, job.mime, job.done = path, meta["total"], meta["mime"], True
                job.used = os.path.getmtime(os.path.join(self.cache, note))
                self.jobs[(meta["video"], meta["fmt"])] = job
                kept.update((note, meta["file"]))
            except Exception:
                continue
        for name in os.listdir(self.cache):  # whatever a stopped run left half done
            if name not in kept:
                _remove(os.path.join(self.cache, name))

    def resolve(self, query: str) -> dict:
        kind = parse(query)
        try:
            if kind[0] == "video":
                info = self._info(kind[1], "opus")
                track = item(info)
                if not track:
                    raise Problem("YouTube did not give this video.", 502)
                if track["live"]:
                    raise Problem("Live streams cannot be played here, only finished videos.")
                out = {"kind": "video", "title": track["title"], "items": [track]}
                if kind[2]:
                    out["playlist"] = "https://www.youtube.com/playlist?list=" + kind[2]
                return out
            if kind[0] == "list":
                title, entries = self.backend.entries(kind[1], kind[2])
                tracks = [t for t in map(item, filter(None, entries)) if t and not t["live"]]
                if not tracks:
                    raise Problem("That playlist is empty, private, or YouTube would not list it.", 502)
                return {"kind": "list", "title": title or "Playlist", "items": tracks}
            tracks = [t for t in map(item, filter(None, self.backend.search(kind[1], 12))) if t and not t["live"]]
            return {"kind": "search", "title": kind[1], "items": tracks}
        except Problem:
            raise
        except Exception as error:
            raise Problem(plain(error), 502) from error

    def _info(self, video: str, fmt: str) -> dict:
        with self.lock:
            kept = self.infos.get((video, fmt))
            if kept and time.time() - kept[1] < 1200:  # the addresses YouTube gives stop working after a few hours
                return kept[0]
        info = self.backend.video(video, fmt)
        with self.lock:
            if len(self.infos) > 60:
                for key in sorted(self.infos, key=lambda k: self.infos[k][1])[:20]:
                    del self.infos[key]
            self.infos[(video, fmt)] = (info, time.time())
        return info

    def job(self, video: str, fmt: str) -> Job:
        if not VIDEO_ID.match(video) or fmt not in FORMATS:
            raise Problem("Not a video.")
        with self.lock:
            job = self.jobs.get((video, fmt))
            if job and job.error and time.time() - job.failed_at >= self.retry_after:
                job = None  # a failed one is tried again, once it has been left alone for a while
            if job and job.done and not (job.path and os.path.exists(job.path)):
                job = None
            if job is None:
                job = self.jobs[(video, fmt)] = Job(video, fmt)
                threading.Thread(target=self._run, args=(job,), daemon=True).start()
            job.used = time.time()
        return job

    def _run(self, job: Job) -> None:
        with self.slots:
            try:
                info = self._info(job.video, job.fmt)
                if info.get("is_live"):
                    raise Problem("Live streams cannot be played here, only finished videos.")
                size = info.get("filesize") or info.get("filesize_approx") or 0
                if size > self.cap:
                    raise Problem(f"This one is {size // 2**20} MB of audio, more than the cache holds ({self.cap // 2**20} MB).")
                self._make_room(size)
                template = os.path.join(self.cache, f"%(id)s.{job.fmt}.%(ext)s")
                self.backend.download(info, job.fmt, template, job)
                if not job.done:
                    raise Problem("The download ended without a file.")
                note = {"video": job.video, "fmt": job.fmt, "file": os.path.basename(job.path), "total": job.total, "mime": job.mime}
                with open(os.path.join(self.cache, f"{job.video}.{job.fmt}.json"), "w") as handle:
                    json.dump(note, handle)
            except Problem as error:
                job.fail(str(error))
            except Exception as error:
                with self.lock:
                    self.infos.pop((job.video, job.fmt), None)  # perhaps what was kept had gone stale
                job.fail(plain(error))
            if job.error and job.path:
                _remove(job.path)

    def _make_room(self, incoming: int) -> None:
        with self.lock:
            ready = sorted((j for j in self.jobs.values() if j.done), key=lambda j: j.used)
            total = sum(j.total or 0 for j in ready)
            while ready and total + incoming > self.cap:
                old = ready.pop(0)
                if time.time() - old.used < 30:  # in use right now
                    continue
                total -= old.total or 0
                self.jobs.pop((old.video, old.fmt), None)
                _remove(old.path)
                _remove(os.path.join(self.cache, f"{old.video}.{old.fmt}.json"))


def _remove(path: str | None) -> None:
    try:
        if path:
            os.remove(path)
    except OSError:
        pass


# -------------------------------------------------------------------------------------------- the web --
def byte_range(header: str | None, total: int) -> tuple[int, int] | None:
    """The first and last byte asked for, or None when the Range header cannot be met."""
    if not header:
        return 0, total - 1
    found = re.match(r"^bytes=(\d*)-(\d*)$", header.strip())
    if not found or (not found.group(1) and not found.group(2)):
        return 0, total - 1
    if not found.group(1):  # the last N bytes
        return max(0, total - int(found.group(2))), total - 1
    first = int(found.group(1))
    last = min(int(found.group(2)), total - 1) if found.group(2) else total - 1
    return (first, last) if first <= last and first < total else None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "DubDeck/" + VERSION
    tube: Tube | None = None
    status_note: dict = {}
    allowed_hosts: set | None = None
    verbose = False

    def log_message(self, fmt, *args):
        if self.verbose:
            sys.stderr.write("  %s\n" % (fmt % args))

    def reply(self, status: int, body: bytes, kind: str, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, data: dict, status: int = 200) -> None:
        self.reply(status, json.dumps(data).encode(), "application/json")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        try:
            # a page on another site must not be able to talk to this server through a made-up host name
            if self.allowed_hosts is not None and (self.headers.get("Host") or "").lower() not in self.allowed_hosts:
                return self.json({"error": "Open DubDeck at the address it printed."}, 403)
            url = urllib.parse.urlparse(self.path)
            args = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
            route = url.path
            if route in ("/", "/index.html"):
                return self.reply(200, page(), "text/html; charset=utf-8")
            if route == "/worklet.js":
                return self.reply(200, asset("worklet.js"), "text/javascript; charset=utf-8")
            if route == "/api/ping":
                return self.json(dict(self.status_note, app="dubdeck", version=VERSION))
            if route.startswith("/api/") and self.tube is None:
                return self.json({"error": self.status_note.get("note") or "YouTube is off."}, 503)
            if route == "/api/resolve":
                return self.json(self.tube.resolve(args.get("q", "")))
            if route == "/api/prefetch":
                self.tube.job(args.get("id", ""), args.get("fmt", "opus"))
                return self.json({"ok": True})
            if route == "/api/status":
                job = self.tube.jobs.get((args.get("id", ""), args.get("fmt", "opus")))
                return self.json(job.state() if job else {"state": "none"})
            if route == "/api/stream":
                return self.stream(args.get("id", ""), args.get("fmt", "opus"))
            return self.json({"error": "Nothing here."}, 404)
        except Problem as problem:
            return self.json({"error": str(problem)}, problem.status)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return None
        except Exception as error:  # keep the server up whatever one request does
            try:
                return self.json({"error": plain(error)}, 500)
            except Exception:
                return None

    def stream(self, video: str, fmt: str) -> None:
        job = self.tube.job(video, fmt)
        if not job.wait_known(240):
            raise Problem("YouTube is taking too long to answer.", 504)
        if job.error:
            raise Problem(job.error, 502)
        total = job.total
        span = byte_range(self.headers.get("Range"), total)
        if span is None:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{total}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        first, last = span
        partial = bool(self.headers.get("Range"))
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", job.mime)
        self.send_header("Content-Length", str(last - first + 1))
        self.send_header("Accept-Ranges", "bytes")
        if partial:
            self.send_header("Content-Range", f"bytes {first}-{last}/{total}")
        self.send_header("Cache-Control", "private, max-age=3600")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        if self.command == "HEAD":
            return
        position, handle, stalled = first, None, time.time()
        try:
            while position <= last:
                job.used = time.time()
                have = job.available()
                if position < have:
                    if handle is None:
                        handle = open(job.path, "rb")
                    handle.seek(position)
                    chunk = handle.read(min(65536, have - position, last + 1 - position))
                    if chunk:
                        self.wfile.write(chunk)
                        position += len(chunk)
                        stalled = time.time()
                        continue
                if job.error or (job.done and position >= job.available()) or time.time() - stalled > 90:
                    self.close_connection = True  # the body is short: the browser must not wait on this connection
                    return
                with job.cond:
                    job.cond.wait(0.2)
        finally:
            if handle:
                handle.close()


def environment() -> tuple:
    """The yt-dlp backend (or None) and what to tell the page about it."""
    try:
        backend = YtDlp()
    except ImportError:
        return None, {"youtube": False, "note": "YouTube links are off: yt-dlp is not installed. Run  pip install -U yt-dlp  and start again."}
    note = {"youtube": True, "ytdlp": backend.version, "runtime": next(iter(backend.runtimes), None)}
    if not backend.runtimes:
        note["note"] = "No JavaScript runtime found. Some videos need one: install Node.js (Termux: pkg install nodejs) or Deno."
    return backend, note


def serve(host: str, port: int, cache: str, cap_mb: int, verbose: bool = False, backend="auto", note: dict | None = None):
    """Build the server (not yet running). `backend` can be a stand-in for tests."""
    if backend == "auto":
        backend, note = environment()
    Handler.tube = Tube(backend, cache, cap_mb) if backend else None
    Handler.status_note = note or {"youtube": bool(backend)}
    Handler.verbose = verbose
    last = None
    for attempt in range(12):
        try:
            httpd = ThreadingHTTPServer((host, port + attempt if port else 0), Handler)
            break
        except OSError as error:
            last = error
    else:
        raise SystemExit(f"No free port near {port}: {last}")
    httpd.daemon_threads = True
    real = httpd.server_address[1]
    local = host in ("127.0.0.1", "localhost", "::1")
    Handler.allowed_hosts = {f"127.0.0.1:{real}", f"localhost:{real}", f"[::1]:{real}"} if local else None
    return httpd


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dubdeck", description="Audio FX player for YouTube links and your own files.")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this device only)")
    parser.add_argument("--port", type=int, default=8777)
    parser.add_argument("--cache", default=os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "dubdeck"))
    parser.add_argument("--cache-mb", type=int, default=600, help="most disk the kept audio may take (default 600)")
    parser.add_argument("--no-open", action="store_true", help="do not open the browser")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    httpd = serve(args.host, args.port, args.cache, args.cache_mb, args.verbose)
    port = httpd.server_address[1]
    note = Handler.status_note
    address = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{port}"
    print(f"DubDeck {VERSION}")
    if note.get("youtube"):
        print(f"  YouTube links: ready (yt-dlp {note.get('ytdlp')}, JavaScript runtime: {note.get('runtime') or 'none'})")
    if note.get("note"):
        print("  " + note["note"])
    print(f"  Open {address}  (leave this running; Ctrl+C stops it)")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("  Listening beyond this device: anyone on the network can use it. Beat Boost needs localhost or https.")

    if shutil.which("termux-wake-lock"):  # on a phone, keep Android from stopping this while the browser is in front
        subprocess.run(["termux-wake-lock"], check=False)
        atexit.register(lambda: subprocess.run(["termux-wake-unlock"], check=False))
    if not args.no_open:
        try:
            if shutil.which("termux-open-url"):
                subprocess.Popen(["termux-open-url", address])
            else:
                import webbrowser

                threading.Thread(target=webbrowser.open, args=(address,), daemon=True).start()
        except Exception:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()
    return 0


# The page and the audio worklet, compressed. Made by build.py from web/; edit those, not this.
EMBEDDED["page"] = """
eNrMvet2G0eSLvrfT1HmTDcAqVAEQJDiRaRHF7utPbKtltTuntHi7i4ABaJMAAVXFUDSGq01b3HWWWvv59j/z3mTeZITX0Reqwog5Xbvffoiov
IaGRkZGREZGfm0TMt5cvFyPXqZjK+f7svnF08XSRkHy3iRnO+N5/F6kpwWSZyPZ3vBOFuWybI831N1grQI4mCxLtJxsJrHd0ke3KTljNLymHKz
aUDV0yxIptNkXBanwSguimCUZUUZBqMkLvXvZDzLwiBPNkk+CoODl0G8nATHL6V6GMyz9WSZFEUYFKskmYTBJE83SRhM03lJfaJwTB+bpDvC7+
TndTxPf0nyKHg2mSgYqGxSBFnOgAblLAlGa6reTZfBJFlkQZ5OJuki5FQ09/M6WSfcNCrM06Kk7rl1ApIa4BEiq6DG8mx9NeNG1VCDu2wdFEkZ
Ba9KAj+7LoJ5ek3tBcUins+DRXqbLq+o5+Jao4yGNi7z9SIg/NOgsmVQZis1NuptWayynBAW03hLgT8ry2xBY5wXWTCmVhMUtShO8lCN/Zu/qO
khBM6zG5SjZgXdwSK+JkztNU78Jk1u0G13mpbdIiVwHSIYZ1Qf9ebp8ppam5/vFeUdYXmWJOVeMMuT6fnerCxXxen+/pRqFdFVll3Nk3iVFtE4
W+yPi2Lw1TRepPO78+dxTqA9fpEtJ8mySCanN1ez8l+Oer2zJ73e771CkjWkrEP6PxX5/SQtMMDz4iZeASKG4+KLINh/FLyOaS7KUxCqRXoUfM
dYHtG0XyUK2SH9TYKizNNVsKJMmcuQkW1nYJKNr4FBfxIe7VNvp3mWlcFH+hUE3e7o6jT4p+QoIUI/o89VvEzmlDIdTp9Mj5CSxykGSkn8HyQR
KhNKGI8mh5MhEgi19N2b9k/6I3wv1iVXOTw+Ojkan6mu4vGYpgQtDeI+4cQkqfrH8WEsydnSFu6P+geSytRMKZODyWgSCyAbANJLjqdPBkiYZa
gyGRyMBwPdbVHGV4kGb3KmU7oDNH48OD7o2TQBJImng+nApurhnBzET+KRTVd4GMQHk+Gh6W4WE00G+dUobvcPw2CA/z8Jg6h/1NFlFCWcBntC
K4EhqL0w2Hub0XxlftqzPI3nwfdxnmc39F3QPHeLJE+nuskyuS1NeyhxR2tr0V2nYdCNV6t50pUUautdcpUlwZ9eUSnpqqm9CXHO7uw06PePV7
dI/ET//5dFMknjoL2iVZPkRXeczbO8W4xnyYKGPInz644iLCay02VWtj9M4jLulihyvjdPaVHsXepShgB7RBD9A5cA+/1+3J96BEiTNRzEDgEO
Dg8OD8aWAIkMetOeS4DHk7gXq6nxSXA6GgySGglOp+PhYXI/CVLPw4ORQ4IHTyYHQhpCgtPpUTyc2I4NER72Tnojnwh7k/5RP34oER5P44P4uE
aE/ekgOXBG6pJhLwzkf9Fh5yyoT5rU+qQmmafOmzWU2bv0Wcb/jhn7PzRf/5tn6/Pn6tMX9M+jMHh0ejpKplme8M94ir3iIzH7W9oFf6FNhESZ
LJ8keZeSznhuR9nkDkUIK1ckDiwJxE2ctzGnujedQuOiJOyIxAQOV7f7/Wh4qPLAbCize5OMrmnPLeNVd0Yrm1d3V7Uie1Gc05Sovte0CS3DIF
2u1rT/qKbT5YzYTmk6N9+2CpUdr/MCuasspX09P/NGsKQN8UwN9TSgeV/FJCVh+D1p5nSajddFd5MW6WieUHO01cpEDFa3QZHN04kamJAQDU2V
6GbTKQlIXFB3QeQ9SdckJx6tFFajJQlEMqAutZPG9JeSaBxjwkM8Ws/jHAnFmUxdRAxZraZFfNu9SSclOO1g2EOLizi/SpcEPMlFZWZG0x3NM9
Byf0gwkyA1bgvIwqg7weNgQJxabTG6zjyZEvDUSbtP0JIIu9y0i3iadGleYppiGhuXIYqjuh3bWY6pvK8mF9JVuV+zsV2RyHIWXMUrAfiME4hu
FpRdJqCR9WJJOFykS/RB9N6f5h29z0QCU8QdEGa3N0si9NWyq6S9UxKL4pxoh1rVWO0pnJOMNcpZoKTtluWgCJKr0/Z0npgGU4KUoAMxgNp+Wh
dlOr1z+lnFY5Ljk/ImSZYaoIGhB+lJkziJhsHgCCtIUZnqktA9T0rqoIvmmGCj3lGyOAuwvrq8gGh1L06D9YokvXFcJA51eF1RA7xM3AVsGWVH
lSXslOvCHXO6ZCrfMXQeGkQAu6qeEAH2nQVBQ68sIzTaqa2Xk5MTESWCBgbEu4hiOGBftDj7B+iDE24SoUeI0sHNjGBknCVY/Dd5vPIHmNIQ1f
Qz5DNV+7hhER/2fnfWAA7zbx9vUXbNLdcLY09BWVPyJs6XW8oaDqOpcuGK+EKYvFVQ7VVWpGWa0WyT3hKX1EsTqFy6yr3N3lSfhj7zLahFU6gp
wYx0ShCxxlL/5MhM05b5tXuZgyICeRwvN3HhQR6PqCIh8yxgnsGEqxleD7g33fKXoUzmdl7jEU31lqaFzQlHUJxLPmiJ64VZWefOkvXoHrldxU
bczinBUtXhwCWrw6bNoc+8HK2ZDap55rqDztmDEN3EYOk38aHKkm0gBE3O9VmvjjFdXNlxNs1QNvqJ9E3o2tQj2ts9aWhTcaeHwO5WZU3/Y4WZ
C0b7XsnZAMUsY3TY7pAFl97xAzhv33BecBSYgebxcpxU8K5lHhap9Acz0fE8XlC1wZlbppvlKe8YhKgypW37vjkY3VX5uD+DNf4o4+4ypXNCI3
usd8ojtcnJfJ6uirRQ0GAs2xayXmGK7GFa0PTetMismIRGza54RNPT7zu7ohIq6xNzfM+WaDYmklIbefzn8bMdyN+1hM0Io6y2FRvlpLENmyVg
N+ziXvuksTT04XH8Wh9UZ0sHkqN3I0KlIyHhq1n6OjaTijKYkrooVSk4TZM5C0V6BfsLW3OZ4VETN32QuFEbtSiiHVcjUBuDu4yOfBBPT5kzzb
L5hPUpD1ueXDAqMQs+4G5Px1tH4gk1MB/uIoutpLRdECLIop/XaVI2yiBa1mrQ9+5BsWlcDMR28Ae1wQ+qaB5u3SV1qx+IgGLS0CaX0NHAAEoi
pujw8MwogJNkGq/npUN70YIU4F3Exzu6sHQHQzNSJLdN7hYe6ykTeVIQHAUfHwRsW85y2Mf5EEItnymQzhr554jJClFbZ80guSLXuLqRRavAME
tiIeZd2o4r+jxM46l1c7BtI+6f8EbcP3zARjwAv3dajWKcVXz2DKvKxM0Khuq2a4i113NF4C41Kaq2Vb27QxmaTDbp8IVWGvGzBsv22frMuR94
y0g0Z4xraDDNABjDiGGmZmxNTOekmeds52xOJx9g0OgWyZykvmRyvlfm6wTGwF3stpGx3LKdC7JGj7FBK0tvXbB/6a6BuG0qP2OnqtyrOlE2nb
r1ROg2yxVUQGuVDYJ6LhVpNHU12G5c+KSqPtB24KwUT4M+2soO/QGq7sV6lc6ZJQq1IiemssTJclKu0rHiWcgNDu3GS7BGABPHSjunzZ0j1tZo
pnpqturbAFAQrdKxVReGQ1ctGjYx/OOqVtSgTtQh5FnrnH2+9uMRNQN8M4vL7UIIS5k8jaesVNa6rDQ00mY/b139JhK47UTvtQ/bq36rzg3J2J
HeY15Kx8ySNDH0PGLobSX3h0yqSzHbJxgAnM4wqEY611TUwJ0s/MXmKiT+B9FOfrICy79A6/TLDnHgmQHka5rO56cQV2D4foGeVOvJYlXebZtF
u6cfa9ZQM/TF+Wftgb/KkGl62rGTP3mgJfM+tU0UmrQo/4ESUm+bhGS5I0Nw8TAJqW4UbWhCts0ILgp/L6OpNOxZlD9bovpt7AIeRJ/HmfRevC
LZOSn1Jqy/dtC2EdRu9dZXjPNsPu8Wy3jVLe9W1MUtNZvdpgvaH50jE2WcYHqROkTcehq0hGCBOD3VphtTuEmkoArjWboysyvpLkxqZpXEsF1J
atoixUz++cquon42dHyO0RxDESEPWCjukfGEX3oTzmeHTaYFh7eik4iWQGIWe5fdX3CoWcySiaUO8WcRBxcjqMGN6eMOVWfL6VKerJK4bINmum
DMoT5voj9tmDND0QU6cvzUqSx33wyc84z/tpzKNi0WnR3CmQPFr+FWFQkUn448bUzZVs+QrnbsA8e/0T6whUP+JuxKBhEVfD77d8hP/jw1teeJ
Q3WR0IVGHcKbuRioqXiYQs+NsGcNgdIxrTUyqXK+ZdX0nBLRfDSvU9KDDADHVRvPQXSIpO0imukwW5fiBrDF6aABfeNZlo6Thp2iJvtU7M66ot
GaDUMeNlqtmrTnX8uOG1hxzSjWAOTDGfLDrMdbbYhbcZ34LPfvPh3vNdoDlaUmKz+fAh8mmS2vP3OlNpCzIRAiqcCe8tMaTLT+53KQRuqvivPY
rLLPYeBHjVL+Zy0+6XPUvOjcErV1UrVL1CSZ4226/m+zbuoz4wqUxU1aGqNrcbPl5FzrpUee0lYzSHxSjWg3pV99lG0M2D1v9muuTKbDezvbIi
huVXR5v1Xt2VIB6Qy0P6r+u8mGqKyojd76k5n1t7d31gigPXqUc3jZRreryA/zwNCCjzq4u9966I7WSBpqsN6knjJzSybB4/t9NLZUs9hxZBr+
CQH0L+0+u2JV6vteaNL5r/REM5RPFZJcicncyweoQ+d7BMqV7Bhao4lJ4opznGjrua6nNFKzLH4XS55rn0PaZbYezwhymQNayN27LfTeAKqje/
Gguvl6ucRpkJCzw42aLKcHTZ5FwBupe1coRLC2yyxQLmsejjXjCYPe7zqht4a8rM7DYS9n68VoJ/J3rA/3RL+7zWdpixuVY8sVvruVrh5qkG8e
7iL7pctfD56dHXzqId2Qdn8FaejX9eSt6HtHpCZPrwbPh6x//Pks7P7J2AbWVsdVy63vrbaVOLfyHhEIdjIee9NEdt2JiIt2e5imt9DqZUfoGa
eRnvUYoZ+/UFcTbL2D3gPwJyuiWZBwvV5FTnu466p408Lw+rixrACsC3+GM+0ng5koXaozSOPs2ztucvbdehYlW0mSNNlBmo0ffAzUn+aq5ftM
A650NbhPkrxO7opfqx3UpVoRPcWbQktp3qIbbl10n30ipMT+qsCH3nccHXj2mtJ1gNghbZti25S57WrJQyDgK4LWJdETa+Xr1/iUWIL0p0a684
8/juuStF8+Gq0LXSlepotYeEOxouXQL9T+TBxsmi7TUk3FvxBtTfN4QaowlyMRK/PlrDwridDbB0e9SXLFfrfc6yab1+0g9yiJejU+6T2A3iOq
51r0jRCGq4R8WbHM4kJzxE2Szps4ohXnDfcbNnI/vQnvIvGEOlWj8jlg/9ewQK70j+CBgiFDONb6ejjosaDsemccH/2uyTfjAdvrA22yvje7fG
53N3AGsN0YCsENhzEPPYtpcDN1O1r5/WynSyl+r4NMjQezHYGIZ5vvjLTLC8qBw79VMug9wFo5Xkx2AVYxt+cJ6fG+AHzkNTXOJjsO1ernRI3G
3L/fhf7Eo6ATmG77WgFRN6YO5MZUsE5JslxmDEIYvPvmO/rovk2ucCcoDL5LlvMsxFVPotu4CANTVh9MpVtPPixmuJAx2tSPFi2t9ytXNypH8b
+hkVM2AuaHDUzQsD5cvhVy4u28WZvuUl7HCo6Nl5/4WtQDeNdZ9doVmNHJYHNjmdHDD70qxynD3f6ert3zgbcRXN7uK2xsihw2u1AJ2u3luUaL
sDdlT3YcETr3fp3l9oTPzdQttureK4P6JHn6NosRFA4Me3C2yW2XAT41d0/bh9s/X6i7/47Z4TTvOJ9PcOVs65Gf9iub3lZdy+wJfcVVTi7Nxq
PzvektS3gNpzLqdpu3Kog7j6/vlCVNtuLt5MwxAJzdVTfI7mzRPGMvL3dDlQZ7vc0s6JJkqHZc59Svf7zFH/LTlnvfeTJZj5MJcTZtZMU3zUbw
SItqamQYd/BluoCqGMNc5IiBtTwIck/3VViEL55O0k0wJq5YnO/R/O4F6UR+IGSCm4nRcyIlq4NRlUOoUhnI6utkvjO3h5giT3E15UIii/DPp/
uzvqmhVpCqJXe7BAz9W9RuKbd38TSl+vR/bukdKImYg2lYSik49wXQiy/ks0jYaOZ0RXp8wGrDPB4haMX32U2gPLLskNR9K0C0SX9RFeRkVKkZ
1K8UMnUcxNEaN235OQS6wjf9oDYoq7kg7uhQgdmAS3Nwlr2L77NyBs8xBS8NdnDhVhrdSeP094Jjn6hAJSTo8/qT/rxe/Q938nFRZU9w7qZJD/
jFHCHbUyfGF3o+dlSYZ/Hk3vLBLCvdOnA9IYIABs733s+SgFOIFtMiwF0CIASxOObJJpkHxMWJYF6jiCEQM0JKEXrYQh606/jEASRygBtLGmz8
5hmcTLr42OM1Pc6IOyYlgUg8zZ18Oe5QHfA9iD1TnfM0sUO82BOr04KksfO9dT7fC5hjk5YEt/rzvStCt3OJ4nzv37L1+/UoYUf50MSqCeEzr8
P2uOO5v7gDub9KSfW0gAMOgbpYjzA/IDd/JQLbQE8TbeFmwc6eArljwUq+7ZWD+FR5QyXGTxWIh7eOOEDVxl/a2EANDcvUoj669mcTKYR7EgpW
NG8M4P6jcJNOkmx/sRqqXzfJiOhnsZ6XKVGPXhmNS3OlBwBKEKhnCPMz6UqCqvt+xssCGSRFkXwgQYrcKEisUNOCcQIfRYFLGUWwTKi6DvOE8w
IsMsLhXbbOA1phVHeTjpOoilzU9mEjTljB6bfEcMGQaAbSMlivDGKf7q8etkz5AoJ0o35aluJXdGgO4sRekGfgIvQbdO+vjXdStdirblMe+LaF
vcCTSoImd/6LryUgVG1pPLxpjkRVa30azwtq/o8cpspjocv1QlDDFUlYWy95p2nYLD8LDo6BtQ2ONzpIVnU3ZgpunES+jiBhtsAxGWSkdd0Bq6
nhYe6507u1RYai0qILumrRAFxp1ULs0g5bdPZ29Ir5N90ZYlB9KRrYa+KEyj9S1dYfHqQq8WLrTo0tXhrgX1s2PDM2PcSn8A6xIh00vjqOOMSX
31261JhwEtmADtJT+zkLLV2Wg3qnvZ4mP8sxUUFzBjldgeR8vtfbg4h9vgc9ZI9Uq/k64UTiJitKrUCoBH2/V3B1r1cHHw7IMD02zgnpXGhwcy
VmtfO9AfUvIr38Rly05xkBiTscgyH9b4/d08/3XPf0ZqlxFZezgMD87iA42RzNhvPD4PDH4esnwcm3B78s4GoSHMRD+hf/51si3UF02B1ujv3U
gFN/2dsH/W6uXNRuoJ8l9yDX4Pa45+P0R6ldITeXw1whyprCbbNEL17+dnsdkRq9nk7nSWUvCHz7vTATnymbeiL/6e+tnMyBQPdN7W8aO7YrbJ
NmrHVIJybhIb3wBmu64t87upJ81Q0+PmcgS5YQt7f+veRL6/zxoAF4EyWevZ89T291Nelcfda7v4+OKsuwWfFy2Jv6aVib8LSKkgtTiIxPfmlp
weVfErWQOZP8lE2QtPN5dqXgILE8nvtg6I5dQQNGImlK/ZSmtGprZBXFhotxnq7Kiy/2943EpeJmLq/4FFlCTupwhBy3Mpjm2UIiEMI4keStgs
Uyqbgk9aGI0CDUpWw5vwukE6oRl5DnCo55SJlSoZzlpDVDobrJ8mtSY6KfiqD9HCE6nyOWpBEZxY0NG2eyTPJO9EV7ul7KdthGdDOxG7XWhQRS
HJetM+ylYxKryuDrP/71m7df//FdcB58OOqFsFeFwUmf/jk46iFQ0ZB4/uWZKf/y1Y+v3r364XtU+Bi0+vv9o9Zp0IsQ+I++jvlD/Y7444l8De
mjz78G9GsQfHKAePn1N8/+9Pr9X7/5C1pVzh5FcYpje/ZvWidhcBWzYT4kNCc/s00sDEjRgXnwUyh1CDe6Di+HMIgXELVgb6V68BPAYZGpgHa8
4tTaBxOTDP+71EUlMmel+CJloy7BwcbOQxrphMNioDtamTg2MH2NZ9m26mWKgGcHAwBJfQypHVqfqsXibjnWOCDqPBU0U/tsi0W67kIZM/0+Mg
Rba9GmmVAdZU/ERHPYVnSva3MA1y3oGxzqUhLftdoJ83+eHNhCnClRvXil87hM1PxdJ8nqDdwZVaauhuiy/uxz+FTuQVka3KG7tMSBSYiM2hsE
qQ1pZXeC84vgO9ricSWjPUtD9RHftlFgI2ZyqT0Zvc/+QISGBiYjW3OV3bSxKCajYJ8m1akhhEEcIr5DJVACV+tFB4fBI1sb88ywcRGmLkJBh5
rDn7OAGAOJhdlyUkARm+K8nQh18tx0BAJ6DyMi9QLq4F4QV8TphGibEvYDXrrSG4rWejONysx9+4tCWJmtuFkEC3OaHRyiUTbFSqOb7S2CAFR7
3FTfB/Cw94A2snyUltIIE5BCaO9gC0IlAnEDRst1viw4UAEweyptEHp70QkoxvBJUvZHSZ7fHQzaBfcnTGiOk26CAmnBxQXBcKaYARq21ds2xC
eKt+PgcdC7PZoMRk9Opocdt6o0WlKpWCfgg0eVEhjtMvjvNL9cpX/YoSkJ/iPod2zZ/35O/zxurvBElT+yFRSoba/dYUfBBGQNByfDk6Mng5Mj
FRnTBF2UyfiBKIS2vBflLcGJ/SRSKc+wTb3AIestdfofkifOVw0l0Kra/P6cjALOCp69eRVglyt4I/ujii+R3awQMTnLA8RZ5N8xZpFEnWyJ4+
MAEaKfh7SnlshB3XWxjufBHyPphXad3pN+0F5mAck814gMTAuqg820e0BVcZhVFLCfqJJpSerzlHba9XwSQGaPaYuaPKeNnZiJiis8XpekwkYG
MWjij7waSSwLg5+ZSvkjOD8/D1pqHC3gxqbqIbWCr7A7KIImeabfa1MTp9QOczMaxTOgdBHy4EmPWqzWYJGEhRX1z6dWKX2z+DBJYUO6IR7EXj
1/m4Af/c1wFIgKiKeZLBmVaRlcZZBGnCVAKtIkyV+9bRcxjKZviUmHQbYqC03bikEqRicrD/kRJ9Hyi2h77w86sgdWitAvWaCKMBWviNO5Jn7w
Zmn8UdCPBlhBESIKE7G6VZa6/JikxjY38CiwIHtlcZB1HiyTG4eG2wMim3BbjTy+oRqY5TGRZZk8J/aY5PfUIdyeuxyER8wsgyZ+0Bsc9Qe9E6
/KtR4ETTvOqngdmtFv6weTfQ4W1jv2SumT+Dxog7eMUeiM/jxFdK7x48eWOakpxDqOb6KrpHwxi5fLZP4yLuP22PAM01QqTaXU1JL+oKnJh/QS
NE+jJq73iFZJlyZVk3Fyu2p3r+krNUns/gLqOGAn8H0eR72rRLpKqKsn9IehxhqYpjlvstO5sgTyrGI53tCKLozdV4b2k0bsdJ5lebtNyOr3qV
8NLX0/OaxAJminXb3TaUI+/pNOg/ZPQALG/9Nl8NggANvSIa3kPi3cLuOB+jwhnCTcm+XDn76w/wqsRT5uoLV32TofJ23avig/GnGazJdLC/OV
XzX9eR1PvmHRDFXnq0gYjmVCnPjHiO0LlM68q21yMT+H/tLMVu7KpH2bBItucNJjgUPWs8UVD3aI7UrcD0xVkrGeQBY5kuqHA1Nd9UZQQZ5fJ8
vxHS2a8kcA+Kx8TxJxW85+mwoSnZFYsyxJEXxLbb3P3GraA8JnK6Fwmy5ooN/xxjrbjc2ZxaZh3pxq4dFo7R/3OKeGaFPRxTRmmCBYEmW35yuZ
N/09W0nP+hvgkQJZpks+T1b0wQeI7Y4nlaAkp79ljk6bXLtjtnTswKwuGl1VKZfQVTkICvySYnikQI+FsjknlbecBTezjPiPPhWRTZdrFOriMW
2T3obCauk31M0PXKothUX8t6K5ErQyQhX9Qwzz6JjGDcZD/9AnMFph/9JQJHBJJhbokhZoLrRIIpdCxnI9n58ZWW6RxEvmM1/cx+a45GPdF/E8
5UmD5H3aU1yYbtUm8808i8uDwbM8j+/ay47tFmr51d3DOv4Y3AqHNT0TyaLbM90MQcVFHvEf7RWB5mYkxTysF+DLdsCCICo/fmzRyY09DY4xCa
rn/QA47ifdoY9f1l1Smg84fWU5P9nAnhm4M+ggirjB6/jKZStLGtwgdDb0tprBIygc8wwMdcjRnr0FG4+bUK6at4UNBubca/+Mfzw9V4Dwp7s9
oqiDwAoK56jhIrHwp4KGQkUudd14/AGf0B6wuSsUPgp4zJSDLV8TibstxFAH2lyAxEl/50797Q2FdHeYMgDXx3ylcBGjaZVxmsky45LWpjIoAi
etaAuGd9MgeHjtPpWaYiKQgtaROmVmhmxO7SLVKaGZ7Ce7EkbEwTB1ZlUaDI9WC2YBZ/zrKZa//Hx8ztalqhDDrOk8cMmFSp9VZ5LBi8s2F8ce
DwDls8Mi5omT/0jy/UqPggNJPPYShwbzRfAIHR0dcimr9LMsJG0ZnVULfYM2hkaKKsnLAdSVoxDyhzuZXzKuaDILmkj8jopxlpPWr3D4EeM9xT
+0ESPnlEp+culJTSaX//3vnTZYahlAbOG8UzMfZou4yViPvyq0KbMIJhkpGZBGaNud025KPKlY5yTkZlDI8DaLiAMyJco2uaTZynM+lsRUn0rz
yoLzPk8XRDTeuz/w2IBFG+EFJ6S4wOgHrRDMCLZU0t2VnwDOmM8AJW1F8XXCSs2Inzhal6qbLFt9fVvmMZ4dIIVuksCpf0qgcLl0SY0pvY+6pR
bkwijc6YLRHT9fdItXZdgGRktgcBwoV32C6cWMdrakE0pX/n9uZul4pnRJ5v9iKx7PMr1VTvJ0SgtwndPgc5oFwvXE7LjWlBXP01Eei9hLM86z
a/ZXnZs4GpteJSAgt/YHW+TSsINtBRSn3ZLL9g3YJGH1qHEoCUMI6nQmmQ2/ZjbYOmjsGYSYjxUhvlFt66tdgueoXZU8O2Gz4K4aLHxJ+4dinM
5pmjMW7yi3SZIjgbXazpXXCsyEqH8VgUhNRYiX1Yp+9y/vlvEiHRcvDK2zuJ+UrwVljiYWMHRaBrzi3vTXGE66O+RD1PTkQ18DbMc3cVo2Soud
qmrYc1pg1roGsyaxfuHulpX90tmoJkpY48k66sg2qhON4INWidtPZMuZsHCzIJFEsTNnHsRAyx0UP9MAUXM/WLAWDfzTX85898e37wcVPY4rMw
MEU+QvknI6QrmRy5qICKghlDBKHK0K3L1vs/fn/iO2X1OpR/sGxiaCNsA2Ei8sJttIfrmTrsdzuMI32CvqNaVsfV4/9C5ZMqq0/Fm6KTfdRGIO
yYP1tvu43xMxG4ai5i6ZQbX+dNS42Kaj6mo7sTVdfWrCfemv6UjqNuc+QLeygN199toJlRHDIwKMeZu5wVtGUvdxcFzRE76w+w3ImpuOR0X7jt
aN2CWGEJo0XZu9UNvl2hDYAAJ3gKXjGv5w9gU9mWQwwv+1uwY/7VwMPXcxaDs579UimXQq2uquTeiTu915/FGbJCMckhbwuzQU0R2CLV4vE0tf
nMJ9mCRcwR1HcVmSJODSYW/AZZM5STcugfaHrnz0LqPdG/oKH8GRdIBQACQqrFdyuHAMkWVKQhVJZvE8CUUUQpMTETv6US9iU/h4nW8SCQVK6k
R3SHKNHHUVNC+ltTW/eP3qzV/fPvv+D1/zeDw5YJ6uXqCZtm+pBdfpHx0cH4aql0YtNeTjBwL5Aaqpt9ND6wUR7YtG0+941kALb8hHIoY8bw2d
M1Ci68YQ+EuSR29JGBW2nl4tqSx0CxA/6x+lsSmW8XLWbseStq9zO50G6Zd7qRETn3VuQ9qwd/LkHpwZAy5DMjAWnV3oc8brDGIrBtEoZV2fbR
2NYrQYypucjwVFVFWnZQPvBM8clkmZprM3ImwVp6rE9sfnCljTYuvRD36CtOV50XhExZWHtzqFYWD4bAFroa11BCIyYq/FvjhPRPiIFj8VHesA
8PbVj1//9f3bV9/BD+EDAU/QRSdPLsOAPoaDA7CjE/k6Phnia3iEzz59hqzN4Isz+keXl2e1ycaOjhsd/nSD9m3f1vhBBZkkaXuk/xmJmb/7lw
1z3Ze5LisyjaPPmSZTabIqJEzdMwEU3kdZVqq5/L7NVW1UStj9w0CrMllZN6TAtfte7T4hb9poqjZN6ZHpCj4RvvvT27c//On7l3/9w7NX3ws/
CYMf3j5/9V6n4D01NhQJvYDCCkYhyAbXQ3Cpa8X+0bR1EjM0xNPho0i48QRfM/0o1FFbf1PGy7+JL8ANK5zlbcQONH9WXjOkR36XTdbzpN2yjj
StTjAjmi3W43GSTFiLFV1yLKeVlkby9RiKAjXrH4cF/AUhBX9IT/9olZoZHlPl81L6V5TUKKW24iUI7ssv+YRIJahsPi+SxmpnR167UzT73979
8H20ivMiafNP+PUQbqZ3betKY80JXE+8hJTtRZKy5ft6Ipf7MaM1iqV46bWR5v+aQP5ptfSg8v+WQVB7Q8pwShsmTmjnGxYRVT4EvVyYIacgXs
4mcdUGLXEKtqLquZYu8AfrUvDR0cdQZac+tuFjVxJAkinRzkSd1WzONGlfnVltVJp97hzqTsPgZ3E98pRdY4XyIKgcHJiyI31+gD8kUTWom8Yi
Sh0SKliphaJUEXdZXSHK6LmNVw8b1HF0bdxGJer/daDOmSscY2RYgI+R8Uy5xERRxH5sahqaWKD4uXlskJMUrzFCt0okvmVsyZzi1ucatfnBM8
oJqLatbKRQikXifsGmmnMcfPpp3+EqNRFucrsibSUtW06BV7jNQxy3ZCkUpQo4DRATajVSiSwT/3xs0OuxP5qdui9UaXihsC9Xvl4grM3VOs4n
7LkWysPQxSyZT0N+KzvAW9mFt+LYgfhcjbn9h3ZlVVMzlPv8j+0WQCYe0AqD4TE2z16lIHpRRefZDX+2QrP3m3IJ0Y1xCowWMSkKBJz4UFHdlK
mqR9RkWyFakmRTzc4eCuLsy5R04JwKmB1/doEscEKmubZFQsigO+doA1h9NBJCZ5RhQGSqBhMGgjI7GfaNc4TmmKdscf8b+wb+Dc5lU3H24OOP
bKpEnxuemZA9Q9jl8iaj/YM4XSG2xDIjrW+W5C4m0dHLHOzyD6z5msTX2Q0n9tzEb2lgOtVt5RaE/uG5d1bbP4JSuS3NQdHWxMuzmjH9Hdt0/m
D5lpoATEfojSjU5SszR8A8j5fO3DlVbzMSUezv/uWObih/4JQ9uAx9NNX7N9nfyzJ3tjOkPlsotmDPHUQm491WCQWwBrEH0zNHeEB7rqjmW3ca
OiZloVpfRIfWZD3i+/soTbPwERczRkn+w/QVqLs4xTmYTvqBxfCC7aYikr9weNlpwPgZe0kDP+E7cfs07I4U77MmuA1qvJFAtIj5qcYC5ox2S5
SGVnMbUiPL8U7XgjQEXHA7Z7MAPAlRiuS7nEWNdhLh8pLXjiIbszF47YolAgsFBLKjTN9r02EetpS7AOs0VDVoNNPUpy98Iwif1HhFO6pzNazt
3VqWxAqKS8qcUOMdnPrnpPSZh6P/UWo08NOzotSN+HsohO3ck17+HG+Sd5zMFj7+FWkt2FWYTSZbLeTQhzbN4W3L74PrLJuYikJC6I82VDXuL/
wGj0ALEGFltKGPK6dNi2/xYXYRLm6wdntUrFLv9BqnOBNThVyG2mvYwgwXlP5Dt5/Qtlbfn8RPHC2o8yqSsUYZ7aZFSoIRn6+XfDxH29ZMXwFQ
x0ocGYGf/cW9KG9bp1bfJcycHdpB6g9rRVDRQQNPru8eT9g0eKT3Xt2wqQtfAJAjwFjhB6xzDCQf2cl+ObpTG2u2UpckcOoG80Lo3ITF8Hmccs
BHic4cko4kx3iFlFmsaekWM2JDIIoi4za095j4p1DDchSHzpSbAhKh+5GaEsD31x6rdVz8ufbTni9YvVr6SC1kMdqFJcbvXtQ7NEU4qaHQgE9H
pIzy9fYpcshiZs8p9s1ITd+wOn3u9IQG2NBCGbrQhB5JNLXllWPwQgOD15S/L68Uggwfo4SqvN7fklUX272W78f06tluLK+eb8v3Onr23CJZV3
xWS7pvxjwmsYqXPmzvWMR/w+aPNofbWT5DTBZr2e5Fx4e1Rp7f18hzrxGvja10sjJ0srJ0snoWMlD3U8rqmanyXP96zpWfP6CyrWKacYht9ayK
SCaCJgWJKhmJAaY/n+v5WQ4HVtdoxE86LfjWDG80xHa1ZigBHyZBLD4D2ohl3J8KPioLxmk+xiEBteRvv+iiJnHLEkLWD3weKGtGULOyy1UVCE
0r1b2dtRqXKpT0+A4ZsE3gyHGR5FdJU6nvkIEyHlg3r1/7q/jm7dtKwuu3PiO8efu6kkB4NNuNaZ5GZqaCQbeeNfjyZT4CQ+TBpry3u/LesozY
3OZbV37U/ZhCjCkriKoqO7PfNmU7qHvdnO0tBpXjYm7rlIP2IHN75rGVN7sOTwBDQPAIcFf437e+ffv+mxYyJilskuPE5KRLyHgJZ+bJ9KXKF5
ZNSdl8nk2n38SwkYqVTxlMVlWDSbHOQQ6A1JgHKe1tQ1qdRpT/YLbMhKQ6Ejvurb9+/Lnl0k0EwTUb8C3lDbChC49Zh6qyAb9ayvlyqLoyaWJ9
xSWn6ug5sWH8FR7AxUK/SgNxiOgyzd6x2GppwXeA0aVeZMX2UvUW4a39JsnTbJKOoTu0HVpzk2sHaHzD8pKmsDEHfoO17gi0v6u7/tbuek3dYX
R1G60LTD0Xt1WqasBfFIfExbp/59/dCp+ZxcUPig6+/LJt5zPS4dL+ArtEQ/q/e86CXluewaKhRQvyWVP+v92T/+9O/hcNCrfgD0P+C+vtf/G5
bQWYzrY2CMuMNm7j33e18e9OGx59KgcOn4p8r45Pzr4vNzlDLMh8AtdIYrrqVPNOlBdfR6+o51S9rmFRotHYHQld520TYA+c+lTmHp8ZOW/Klh
uYCp39nFJwGpODXTYmX57ZuurW6wehVwyhYiRcxJCxmtR5zXeM7g33UC69lYEpZIXuKHfePxroU3RLJFIrtEP4kF6G/oBsikxEbQIoze4LGmRL
EvrQ+1QsxiG/fi2BzuTWPnRyphE+mUGcM+XsIQqvdRPxLJWZY5ZR1Kla9YjhPj9Bt2aFh6WLH5a1HrRU2XPSlKebq56ti1mjzQiOJlqXC/YdFw
+QF+XtsCYh29iSHIcVlbPVkITDE9wzMfkTjU/S05eSPsN7SpiXspzjSgr7CuMmJJsHMCXKTZhEdjgTL6HjL5dZRSKXA52t5jDKjra6hHzo9nmP
qQgUTE+hM+ehN9mhNwmhM3OhnYlQob1JU6q0yTqBqegThISf8SdaOXtUppqblz6l75AHH7rthG4DfkfxMp7fFRVKfqYSDTPWpaLptHyX/iIeWc
Pjam6xyCS4IlgfwgarE/Re9OTYCH08M+7uoKtXzr8Jx3JY7ThO550Iq7XdZhe1yhGvOzv+MWzNV/SsbiWq+N2ZY/7ya9zjxz01uwlVULhaze/a
6rDf+DTJjbGE1FXY5kOJFBTqG76+r4nrcNAJuII9D8df3V+CC8WST02/j0njKNUtOtW+9mWIVBQl5Jle+SiaNiIfSBgxYWaTsJhYv+L3E8Bpko
OcjJIpriFYo2AqN7wLPDjULp1wkiWvjJgvQlM1NMh3BTrKOyWe3MGDS2sd2g8hns/bH9xpDx1/hcvOmQZVUD29teizPhbTW5/98dFwe8FEQrLa
AoLZAq8Shhw2j/JokWzow5578HSpRLOtINEeVjJhhdQ4QRHhPLgTfBWon5wXnAZWD6jUNVJoaKogqaH4erSzIxwju/1QevJzNIpomr6Ox7M2gj
XIGbBpMvmZNlevUeqYmtxwQ3a43nUd1Ttu3+jgIoxpTopUAnuk1YagDh9Vj9zeV0GPOuvLptj2zgj9Yn1vcESfN2k5y9RZrj7/w/ltAkpcZjj9
DSZJmUCtPfXOgFEAh8QJ25IRxQfrjOiwCd7X2Y0PiH8kpSDDBWU1dPGP96A169ke13X8Xp4pjz7Vh2mqHx15LakDVTupIzOjoyopYTr4TLw2k+
Lip6eSvzqhMsLpwxmTo6a0TpD6zEehRxptmE99jlMp129eFbp/VVpsfpVc2jLdxoxfYMMCldMaFzUyaDk/ArHr8Ck2tXLEg3gqp845UrUL8Mhd
HUg0Fad5JKBJPnTyJobvF+l5wQccz7Hf6e9oOlLenkxnJ4c1aLQVWCGIWzTI9ovBviGldOuL9NZxJnXjFizhqKUam460iy97O404MsChin/DLx
vCGU8kGX2uVSC8hUS3+Hmdjq/ndzX+9o3mb+jNhXX17Pm2nOfPvJxam6+WlREi4lITka62ldxCpnx24s66Du1jZorj+3hdPLSKZ3LzhY2KLW1i
VzErcGo/4N8RZ58GLZqJlsuJpBrimLAO3sIm+GXF+mCt1N/jzVAqy/Fv1U1CJXwTALSSY7X/18zoRRYcvwSvxR2Lyrky9JX74YDnEaCnUaBwfR
KUGV3N3EK1hhoNJK8MsH5hDqq1Y5rFCuhVoTQeKqr5TrOVDrVVrwKeDPYr17fW7VsQdKMWvUwlx/yyC3/AS63H9lNSWiB35STN5RP43wz4rKMo
q0OBOVwAaWO3uunwXVoXP2/f3lPgtVOg29jC66YC3sDi5RWriO32QY96qQwRTO3Y3BF484p92xGQgc901LkNxz2g2riE0e/RJn+VJ4kEFcFDDL
nnh8GHPG3HItxVlxOWbQalo1PGWaFSjBbtVX0bBg+oWcV61RIZ6sBYdnIlPBZ7wLvIrFop76vp84Y82RjWIEaxDgerE1FNUiy7r4GtbDuauVJj
W5eIssBISeOhTk3DNXDQYSHmsGmfv6u0jrAeh7hqDbDk31PHwu926NnT9K0IOy62USEQ4qG+HCF3oQ6r/pTxKnlLWknbCQDnNMNx4EIHXxwUSe
+PvmyszEGCcJicFCvGT2UsOg0aJOLMkWVU3Lo2JzbQEkwC1bLmmn9PxdcjNB6JcHDYkS1ZbjQ9PkIsLHjHzxEAg69Ekrh5l8GCBw/KOfFrZJkQ
lr7VS/kHsqVJj0treF8SX+PYf3XyhylEwYy6DWxZrB5emZ4z8UrLk7UoFwvCgGjrl8rVDM5xbNLa/UvUbT+TG/CcOeqF/p26MIU++bo2F8RZhi
rbvmVy+8UHWSQxVrLb1ZtX5ixCbf3u/kzrGlez9ZkBO/PbC99y8Y+DJbjZj4K2Cev5gRZHurkUzf6Q+UPvIAwGzjL0Wksidp1xFopX+pM2W1hB
pDIa43zoDTnk+2VGTvStK7iz5m4OxqGlwU6ur1+stmVXBCbX1cVlE1gbMvEn7sQrGfPBJZ97JXWpiolHoj23V0kuL/bqA92Nubypsiq3uKq9ib
FOrY4NTfPGWj4s/1LRkTgmU2Vurvm2Bxcg+fIbhENoc4iM1n+06F9UcdJdOuSa5+fOtRFNhY0XSqh4xSN5nc5xlNIUacCWUReQ5TauCWBnTFbu
hdaPMozTwBnuqY5jxTFK7TWcT5Ur4xjMl82DAY+MYRAmQNhGdWPsWDjFQOCem1k6T6o3whEy8dw5uXDuxlzqm9Wyr7m3Zk7dr8qhFzeDdi/tzW
z5USloyMMckkgtIRMO1dYb1ijXFAZMboWeruD3Yu75LFXsR+9aSd1I+dG/UMTz3zZ3QywXxQ7El4qytYJM3THqVAhL2oGpXhkF2+2Jjpr6sXo7
CcZP1abQmupfrMMT9j7i2hwQGauoZvJUsbCqcbWC7oVEwhL/7Cu+aja/k7tquL2cqMjNHFUEhs6bIIZMyu1ax2l2m94SbKMaaQtlIx1uiz9y94
I5+ywrg7e/JhWbUZe/KtfBdCHOZnlCrObRaLXw2pYC6g7IBcLnSEoxS6fO0auhAe7idYYHyJvA4VdTcbmVhBQbkBd3iXEBeATeNwqeegeiftPY
DdGIBTd0t7+Oez9Oog1hRzSF9RqU0p7lvDZasLwD0x9n8b0H+TW47FTy+m5ex7+op9O9Hht4aOORgsGAuuPX8W78OcgJRfjytmvmaQLGFbtwj+
7E1RiuvAXuu6dz8Y0L1E35CVtU2UdexXMbX0tPIA7fuG6mm30enKBNgFmK+4iQLY+nbQjBfNjrNJ6meE75Dxx8hQBdLBD/viK2wFUAk3X1dwj2
49bLldV7lPdBhapmMtQrvzrewLOl3CqRMBz8uIFGOXs5E5PDvdU8m8thNBfI+cGgQs5T8KyQuFbLc0NP+YrshTbGZKtk2YnMPVvph6Pef2y+Ce
uGy/Cnt3rv1SnJsoT50hd09Gbl4G7pXLnwXKb4cXbHM4W9OZLJMzeN4085LsXxuuALZbgibC6+QlaYeF2oMHpZPGkLSGZyZ/HcupFU99Y6YNIQ
kU4wWUtgC/eEym3kK/cr0qVpl/8+/t5txzl6a/uay5dOA/Uwb4biBAcdDwYBuTHwmzlf9gELvbE+DtpNZ4OaW5qZgXph5qWqFXhDK6v7m3pRD3
zCGUbFf2peVrzTzFyo+OehCkt/P9r9QxfVe8fYc+7aHviSsnU6oEF92YD9OocWeC/Om8HigKUHnRqd+XukLBg7IU1Re1QNlLVk7PR5JlkYF1wn
IDf7vm+YQVXIO3D3Yue4vdh1VpXgzegZcgjXS7475eMoqLODHYu6hhtvJ2BIOt76d07gPbDFR6zn0btPYxoiGJbrnKhpXVQBd0weipyQU9loNO
V8rIxQOqg1rhnVJ9WkfFcWlUsqS8cw/iBMO7Qr8/WxOtGqKu5JamRmKwGqEi4onvPxPTtwIPAD4gZJlUlaaPoyu7phGSBLjhLatPQ+E2H3T9on
z19MdpbciU3g0XHHIrF5Fdma7u7+Xu3PpyR1kRYfPH/znXoBMFjEE5yI5InoFZnxyJWQ7hwAXl92ksPrIlskyvEiYxaF680I0dgQ7B0PKTYED1
TaNQfk5Fc6+JUt+ITpMJuwvuD2OhiIynwUHHMKpJ3+wA3WKgJBPQq7E/SV6z3iBh9rw68D19bQ69m6bAwBkalzE/fWi1vvSlLvcbWT/ZeKNkWZ
GiDEAPL8uFKHKrUhstSRrlAPLnUgfWWOzziKdlQNE/GP4K3zWr2sJTx8lfsjFpxrB/HQWgtd/8Rvkxc0Gt4WELAx3lElsN9ShYz3Isa73STsuI
qNGoc0JKUy7lRg9oYYk41hP1QJFfyjEkgc6O8RIkobHmRnBHGBo+RYsYCl2vzOyqYzUx2mMh5LRdq68uLjmhtd9UAnq913vLwLXhskmMh2fCeh
diVDLUw+7+KwIUsOU8fXR+Wz24vwmAjfI9UlIp86riX4YLtsmKJsx3WDbHvAd34dpqyU2Yns4ZEgmhZR1V2VnQ6WG9BVPxIrVW/A7gbcwZagmo
wTLiBSQKl+0yYm/Qw7DbM2Yw9+dAW4OWaM0JAOPZ81IKloWK5OiEVHM8ISRAos4JWt2AaP2hqHJpia+PXwYFLx66cNdxiQghwbUebnrTiV8QGp
+g0FBtpEXOR+m5FM2EBRheDQeZ3hUGUobMvTDI/d47dPPtMrEw/vEvqmgvpQvdzy2XTqRe3JtuHrV02EfZahaR4E3gegfmhRnz0c9Vto28H2UR
O2ER2DjRl4lQz/Hx5ER/hzcsl28Gch/vdNGPzBZTKzLJ9wrQ8DBKEbHPWjo4MwOBic0F8EbduS3H8yjI6ItJxsTj5BqOzhUYQocIMTgkCFe3Nj
ictmBKsgJAv6VQ9fWPagw4vQEXKA3lHwu4Da5LCN+LpAGCFVBzeFCLqjS+s8l2iPSKvUgCO2S3gmILKrCEaOXRzUWs0OBasfxhxlXcLoDGD5jw
75HDMMWmWesoMAPx3xJJTn9YRPAV+9BjdiSKUYBwRhYk3S6dDptH8ih3XHqjnIILpRvDuh6zxx6gyG/B5gNJAge0yAR2qLcIxvTS+6HKsXXUy7
LgKOB9Iu4T6hKcDoYYI9lQeFoPwe2hzZkE55q/KGy/PV7xA5VaaJ50iokLBsM0xUo+ZpoexWQas3F7z3GZQ+NS5z1K/AwoERep1OHaYhTL5jBp
9DJ6l3bWKJVQBn9LncJSGpcMNByEnQ14Hx2GmOBPl4WdyYiBUBR0gkpBwdnqjAh318Hh4/iQ5kSfHn4AC5zpA/IKDZ5X2Djm9KeN237DTjX01w
g6OeE7KpIVQgH7xVguIqJ3ttp2LJBqGYcu0gDo8AhKJXl0DkhTY/iKoT2Z+f9Gp6pqHp6SMnHrEyrdTfPWqUYytirOrU+EwIEzZnERByO84ysA
89ccULjpmFQe1LwqkNuvy/BXyJqn0eOKF8ddA355Dwk30phmMh6bdP9aucEoAxdAzEoTl3DR2tMqyeSYX21oW88GjjFIYmblhoXxcN3XcVrbdj
aDxuQ+UaazybrF+L8ulRD0N+6nBAPKIljvQPU1PLRMWDKx0ny8kqPHOe7uu3X5segV3FV8mpY2MXN1V+HT3kJH6/nF2P+ThQBzORh2L5/dVV4b
3Q2vQ6qwmLSoi/SZeT7EbPhM37Z34dMZnLDiJvz+EX7I6TbLxewHUgIsjyu3f8MjxJNVTceWVxPFevSd5y7e0xJW/dFzITDqbfllsO77hMm/Z3
sfzA6RIel0WH1Fxxu9n/8PunF3uty/2rMEDkZsD5MWj9vnVK/9A0nRGjaT3lr3nJHxf8cSUfe/zx8zrjz73WHj7/6eDkDCGtiKE7kK1Ta2mUSN
uE/WwB9pMpQA+OOlExTwmsAcftIf73EgaaZXbTXKw79BEmKk/hbPxsfEqLb9JlihtFHXmy4ykYvVpgLTx7rnxYCz8wfuG/Q1XJJF6BR3g7Emff
fdesoP2Es/itTyhqVMBMxu+QRlM5ecdiHg211Wv5YbdnNFMzOHKcwpFD1VzUK5kiOfxo7dfZF0o4VKrM5opfTGW8tPiZ9qb32BsejmY/ErQrL6
Y7xP/qxQ/fG8aDpXWKbtot+1r7cXC46Q/n/X73Cd5cb3VCa0mtFT4KDmdDKv7t0S+L46DHv2fyWLuuCFeFhnr94/lxdNg9en0UHG36g1++68uP
2eDHo1l34HVNXKuhhaPZgMqjZzwlf4TmgqMfj9ya6i32WuU+7fQnwUnUfxIcRsM+iRND/jE/lCT6h0SnQZf+6RNk/Bz9fBD1COH0z+shQY8GuO
6gR1JKdHIUPImGR/g6iQ5/JCQcRoe/LEh0oO9hn1sK+J8Dkgr5n9fc7qD37aC3Qel51/TQRT7/445G/PZrg3kSPJn1e5uD+bDL/90cfHu4IeT8
+OSXRZ+A6337ZNM9mHeHPMwh/Z71B5susLwZ1tv/YZn8xl0sqMrgx5NZt09DDPqb/owkq83wW390o3VRJ8b+IBjGxwGRFgmHPfp7TE1Gg2eHEZ
FpJMn030FwFA1+9AazmuNZ6mpzfaLXAUF+tBnMukcbBrB7RIPpDmYe5RBXaiL3iOiE/ou/RENH6PkQ038kSSdEQEc0l7Qs1P9pyjH3r/sHyKfR
n0hJVDnkBGrG7Xghjw5xvxzoJgnGtN77g71gfHe+d7gX5Od7A6rQlIu/u7JPTLZZnVmZNGH9YIM1cvgM8ym47wPqH5/MDn88mLms4ZN+WLX7d/
4nuIHAnhbBdbLC3bbyJkmWxPEK3G/sdg0L+9ev/w3Kvgr9eLrpO+xtCpOy2a9oS5zensqW3H4ZOVGc4SACN77T4JjUpHhN2jrzQnkW27AN/ba2
Wnh8kSEUweQ0+HAZ6pNWPFNJ4olyPsWD2nLuDbFFCirRxf2g9l7AvRch8eIRfU1vW+w2tzTvdne8kOt8jO6fJ5BOUCqbSTHTBls3nqZ2OVyVfo
Br2nTj+TsSX0j0gvD7ikTLNmGWd9oWpI5WxfVwxcE8ldQnDfLlidFPJAa13PAYLDhrUZ0Kf2gJsiF5aFTjt0IzfgqG8Utwg1+EFC5FCOEMhd3W
pby0h7emGI6OYOHD9SX7PK5K+nXWBMwCNbgsrgCbYeFiKo1M/fywoPZ/4EFFeM34atnWVSgrdIuxfQZHMARwye968WMdJJmmeUCycLyel4V3as
oX26O0kAvu3BTTSEeNQb7UMOTj7L4GFGWZJrSQrBpRn/c2w0Td8Z9AqToM2IIf+Kei/ks3SKgAwYW8GuqqXVtZtoWYoms80cXaAzxoWh3l+okP
cIIryNL8FBorB4iByoy5qHWoQIFmqMD9ygUlon6S2x+m1v8AS/as/vzKF42PsCzlwjwPh6ORFbJy1F0q+zqLEgS5Zz+Yv16psoiRx28+xZvEBn
P3XmaJ3Wc0XP9MU0c/eOq0UXO5/LjjBSU9SS6eODa1UnzU9Jyb6SGcfgyQdqoTPhEeP8LR+BSTmZBSKdlSNQxS/p0iJElagqOWEf8gnpuXKaJF
0yrjX6Fx7EGa6x2zXoy4Hn4QS3RfzXKZWGGZWBhUdC1/PX/8FMqY4cCsmLng4pNja6oRQWXOiQpgRzm1pAnn1MLcgk5LSxafOGKh92Bs97f8j6
MNe1vlalzacy/nnaQNqyC/czbOyXNbsL1RlpXWYw4uzgpL+/GmY9zS+1yfKjktzH7xW5DX3nA9e6MuMtj6Jrtn7pZwg9ff/tLSN1ldSANKd1TG
RbFjVJTrQPVG3v0cQaW/DoMENx24XoUkgutT5HPJ00BVWKS8l+PFz1M5tC/KZMUBpItZdnPK+P2kWpXXKhwov/vh5Z9ef/0OVnomgo+8GlojiW
C5jCF9tJ7LV7FenAZtOUyZPG/L5ZuO6vkj3w06JWWPI9xT/8foVTsnnqr2g+BNu/UcN46wXaIKR8TmJrgqw842ToGe5vwT9UG13q1lq+U/qkr/
eGsV293bJB7DqNnCcYvUBaSHGmmDQ4M00wYRyqfOJY3Aw4ps/xoruHSvh+LiZoWTGH3/3aBHvnmKtiLmDTFWhlRH3eaB/wk3sRh+XMu3AzjWAz
jobRtA+IU9gDjVAqeKyYF7s+pZHicsQeON3Xy91KHxTXAEdk4x4XbvDZIQ6VXqoxTmPYvSr+VLkMnALoq2hvcrFUzEvy4Ek5MSfdRtaHspiW8R
9sSMIpOwSPUimY52T8VrPFYDpFMVNQ9v5Uo6z8RIpcE0yXKg/P2osK/W/ewXkujNfe0NSS6WMHk1t3DJpSWnl/Q1npGy0DIrvMW+0mVm3gdtae
zp6pN049bO0nHiVMclbPrEhQNDnFO+JsYP2uDhNRrzh1Z/v3+EQfBfnCLQr2NJODbfkUoIJllJ06vTh5I81N8D+R60Li9dYBWIbBtuBsmWBlpT
kcRL+asIfmjY3GEDxS8KNfKBabmtmgZZgyzEf928b54WcpGCSZO7rE/QSl6s2DJBz6k6CX5+9G2apSrnEJO2JfS3+tvlGy8j70KpXCStbmcgvx
oxo+RnkzOiLzFDlb8V0vWB2TTAofnyy3ihkNTCpaqWy3rf5EmXr70prclh9gy3mrgGXstXlS3CDl4G71SKizLaE3FtnQr8GTfykSm37Cnlnb5w
rw4KKOn4JduOpxzk4NIgki+R78CfUALq7Fhs30m2u65uBCaBjddHYWGy8HGO3O8PGUZ36RAS/wzwkHWjfnysrp+FdqXVYQK8/e8d7nvzTKsfzf
WdMAOhTwsc9O1lpC+SEx+rUQOujZBS0WrYdMxStL3o8Al8YtD6Dq6OU95R4slqRqyyiGobBc4JLTm8VtH5mqQSuQdtJlc9+PIQcWSkftwvXCiS
UDeZdzBwddW5La/ppaXco+40sAg9OWqEetLqgkUuHnyNQzFTjUINog4xTgd8APUGgVe2D+BflbEgWHE5ArtRpJAjMWeG5WixZQQKkj1pK4vnN/
Fdoa7DFdKmXGbh0W+REThaj8XMS/X594hchCqJneQKW9UZEWOA7fgb/e1xoKl+QuIrOV3MAxxs8M5vYwSZ2ED8WlQHUstU3pRArJKNW0nH/ZF4
Px0OxbJKlq1tU/6dsU8t9K8KK29vdsG2cYFi42FHc3aaObZqlTMlpjc02wj8xm+siliWwrXI9/M6ntMO1IDXUQSX5rbqboPQCC15KpDpZDqPSw
8rCicvo8ojVuwfJh4fb9oEJgdKw3KPAHdqVkkXTh6yTAbbVr6izUtHz+MXBn+A+1c7lWMwpVRF05QUPhU3bhGlYqVIJ476daW8IDlsCyl/MvRr
YwlqgRGKnjv9cB1xNGtO/NC7vPzw2Evp07ZximLuyWhR6SAMtH8pWxZrHXUe1g87m/K1xKmYNDdnysauXMjjIvnmthaXnKPrNVi6z2oWUNg+2Y
AZ8eUxFQSH1VLosOqbNwXj5Tq9PXNPJt+8/frd1+9d1VaRnDZow+z+8ZOlTUfbNXrdVPaQGIFgtYp7ojTcIZjKiI3uHwM2CbFhXnOd4SHyAaKz
DQ1wRaPW5XfJVRwoLbupx/4T1eWJuDuecgSbnb0/4d6ZdTYXkA2xAt5hI3jv+LbxuztaEottEPYVhIcGwuE9EB5xvkiZfgkWbA+MXHvU05f28W
uFo6fBoZWQ5NmcWv3BQJS84SBUz/ANsZRJHdDFSHk6DZSqs+L3nNWJxm68DRrwdtSIt5frUaBU2iacHSmUHbB5pnkUQzWKoyMzit6WUURmGPwk
6i7cwq1LcAt5oGnGSZ9PcDhvFBUZAG/TfoOQNE4DvDVtxAkHkVtBGA41CE+O9PTCs5Sn90BIx8MW07NsyZXm1DlYfyieQcS0m8eEq0Z/Wt0/lv
5gy2BA1m5xGhcHkpeoQWFwcNnYMUn0tk9+YMQDX95rM4K3QDU43om9gVkcw+PGPl/gQCIvg2/j+dz0vn0yDD0cm7U21GtN1vF2yJWWo5SoJw1T
d9AI4veIhIE4JAa+XbP7ZODM7i62YejqcKCHctwA05HhU0cOuVye/SMs310n3i0bvtnlTy5H8d1vZeHSnxNxvJMPvq7tZC0yFd9C3V9WgbKRoV
7LilWQXvNgWEZSzTUHyI4D1q/YbCfX+PmeGd5DzpCtHr7BDux4t/E9cUkp45U1x6NLvcVrwGhzblsgYUUw9838wCydiI8utJ/ux+rQECIjuwlw
E891QlMX3M8hwUB2kVNtIUVBEQ6vLDcP9Vmb+Z7G6RxLjOh7vRpnC85DI6SnlFl+J8ffyoqAn2V2nYiNfZpwlEooKa6kMUvmKwXT9TK7WZqu7r
J1uR7ZM/oZbRaorj5FhWoR/d+Vk/lKfuYwUvECUX2AWL757j3cCbLVGucGX9hwbbhGCdHOnMiRKLTiiAGVQ/hnL6xHIee/kOeuMWEq+SYZXael
m2mfRf/y2YtONdSyfvLZDSMh1z/txb9nL9of5YW38d23KfbPlr4fyS9TVk6wvIrGp9YsAf3GpnYi4AycHmPOgSCc3Ct/O0GZlBjHyzeIvUQ6br
vFSfs02MUZ4YbWWnG+B8TutVjDYBxDv1gM45bro6fDupzXHhqnag99e1z5Q8vxMnMt+S04pG53IVfhX7cnTWXX3hmqZSWELFKF+FMiN3zUNU+D
7Nq5M2BvrXyXTNL463kCD1J1H4kH1TG3SJQJnt/lNQ1ofsU9Wgdh6XVrDefqcLb8Gr/OvDGoIPP33IE0pSWgt/GcqOTa2FpSQpw9qqXss+hQ+f
i3LjGiNeLRXqCcnuFBuWrL2ZDnjeKeWIsiq7wKnBNr8LwWKZX42zYcUSb0U/XSoL38pZy1Oyq2q/JRNd4F0oDT/wdln2GOyRHe9O6hmKpyW7FO
STsMOjx3btyHU7VAv9KrzclDMDkTX0EFA1QBc7zIADrsQlOfhvFwzyY8gn0MHZUFhN//PjAOuQKMLs7xd/wk0XdV236Wu+55xcuQ2uLj6yDWc+
y49JZpW7mPWAg0xJ88JwomXL7b3nEdi4Uk/bgI9vagOfNieVEkVyRDXf6KVqFEwJCL6yHb//omqqW9gaD4p3Nh3buqrnAiTkJvGkqZGGjKvidW
ThZ2AJZ7ZRR2RH7piEEkxBSREbGr3LxI8k1ScBa75ySrM5W5yH55sytftrDmIl8YxuPFEjD+DnYPLbMVq7z3T4hsdwpwCeNw1uiZE6iAA9bdgi
Fxg5go8reeTCZQBIMn8fAMkCj2rGynobT8rHRhxS2QHsgthQ+Dy4hk8fmD4NG1dSg9kig6HEYhi4uy7R8Hz2KOkf/nZCT7MMuR2u8Iz7Jw2AEc
DEetWgQ3/TTWNb8M/PixGi8nhIqAPGA/pGpBORPioYrZGdVJz2oOVpSkCilx0EQMUcla9MON/r5JVQIeRInWWZUxsUhoLGYMMNyJOuLy7xXiGG
m2hDSlNhkbIQtMmNCk0r2oU2q9lwgiW6xtfC/sS9/jysKZ2n7+CEzZT7UbyWECrtSyh1bd5ZKjVwh8/mYEqpEMEwtpW/DF5vpfqaCMsqXheo3T
WiU+C9MCzq1cWqiHgmEKV0ENpB1L9dYTis2RFlhvNyFpDqJNy7Ypa7bIxw0DueNA2614le4XJa2IxVfp5By2YpJiqbk/vX2FaBF8NV0hEYbfx0
Hr99NFyQUhfOqRr/O5061l9j4u1HhoT+p3FHAkQn69oT5ec5RAGnsLtJxMFkkZI7ZfKzTmVYvN8xo265vyucbeGfTij+y8qK1GDlg34GKvZflI
606mTLLdQNrVm4EuE/zivjlntZFdUpII5gGZh2ejLC+/zvMsh4xUD6JUq/B9Vj6bs+lK1aLB1diAsFVeSf+a3BUc30vxunglHIw0ZsaQ1dsb+F
kQME19w+qkh59PyqnS2VG2E7BzzcUhVyX6OJuWG5/srE5HNRoSEVuHwTHhvVSZMKhHm9JhFLimO6fbUFjbsTwOK3q2va1ZY11VXkX1ljAKtTtn
VQSW2dXV/AECksOtZXNg1vxxi1SuN0O1l/p7CG2cPeOfqxPZCrCjnBGk3ZBiLoCftvD13fKvLHCZFxXnyJ0kYX02u91pmJsvneo+9QtMJqylI8
1MOt4Kb9ZPuKIvAtXoP0mu32ftyotVVrw28qoUYHuqG6JcJor6RUi0wWHnQUir6SlEn2cNQ7WKAe0GLPk4Ql21frNwJ3w5uEvEnVaHrIIOaWJz
ap/am1lK1UXcIREE9rqpvCoIn90lrZ9uX8eIVRY49ubd8C1wK/+l42teLIt4uY7nPk6XQZPU50h7ZpM1DuZ2bagbDxyvVFjJR+cGtooUU3fH1k
esacd40UtCo/Tki3lWjPIi1aIvs0g/VrfLEkYSeOSJ5wsM3ezTqBFSGaDDyHIVPddqdV8FH8wHgMFJ6gfnysDnjzp19zgedWWDNHoi2v7gXPH0
LrAGjwIXC5ceF+G5TgO/G8TR8vRQjsxEI0yNq6RC27lBG05UGWvK01lw5i1hy5zlBj+tLjySmsT5/M54gXJw63/L1u/Xo0STeIxH37Tl1L7/Js
ROEtWkcPcYRyw3FO6awNR931VFU6jUvrQ0TUWJKNarinhHaWK1jZSNFikVJQATSBUh21UiiCgdxpVgnDcMmi833Cf+VDUQ23lVHK7pKlzOuU2E
jDaLr6RM89cOAVZ1UpFet9qiSGA86pmXnmqSzrLOknR0ArUwHUSbyeY9tCH9aQMXIxKtFjutccMzXxUGzbpK5IOEQl/aq0kWFyqih0pUhwei+W
01vYk26Dam65mg2YOeVSZ1po6f7cQfhe5f32hxCznN1oUnKWmhpA0PjwOOTtokBX3U23SvNngOZL8F5OaXA6pYQSRIjqDizSgcZF4BMY5tVD0f
YNVmPY8uwmX0FSg95PhzxSKal9R1HqbxUKhs0R4G62wT7t4OMD6fbyAdhXF9s9AhnKq9ZwcNLn1u6FutaspIKIdRFWlLmVnMbucIBZIH/f9eJs
XdvDcKp6+36yPJBDoYbwBxzq/3lTfpWDw9wfq5O5f3e60GDldVzkOUze9wJkURXyUec324NeHBuoyfLrA9fmxipopRI67GRxVNUoNoNgVvSl2z
TU0z0RTi7keiSD2V+PINHJGFtPrGs9Mq4NISmDpc6v3QX00mIrlQB7M2Z/AVSH5/jT9Jn0smL5Oxig9LZGCCjWfr+STQ8cYDOGNPuBzOm29mGW
5Seo9p1hqs4LmRZHr+7AC6KMbtUaV6m2hEd2UigTzkTAntsz2Tw+pIblPkIhub2DFpNTy2sQvvdVOAu7Xqw8B03m7913/+D2zGChO4kIhN+r/+
83/KS6XK+CKilHNfh/uLWp0d6mfTzCqhSLMMgUG+mvhZQ3W7ETgCCKh1Xfwa+5meAMF9Hv1UYAdTqQbVKiALQ1vIsYKwna/ML/aG0eTHS2srZi
N7eSHw5kIHAcokhDoR7wasTAcwliBdxDeigGOo8MtYHC905zxI258BnKtH/pn35LgibrNYrd9B51vAsNnTLMzZ54H4ULBYk/6ZTQEj8oQ3T+SJ
ANI7EU9YPccI+Vg6u4qJfZMozW1HwTMQHOgbb6zz2Ts/CLHK+IiDAxKr2MN6WaNDhDnTYb+UGweMiECbu5E1mB13b2HwVl9AI/jnduuf8LMLkF
rNW5ul2y812dt9jbtm9l/b1NyNyhar71LqNXmXBe9ovN5g74xHE0msHGNT88Ixlir+6gO3QJb4/H1PC8RN7+z841evF0XpN4Vd7aSRusiOGU6M
JVhXevChnQmmjUJi2WmQshSfaYTGn0rvsTuVCTcb9rbhYyu8FVyyGt76JlE0AYw6F4jbOMF9hEFeScgveO7v65rqznTA1xWWE73ceLDO6YcjLI
CYWKdz96HCPlmsKK9pJE0j2NptrctD97K5Wf2On4UikG2HIUpUc05B/m47dZWDVFehK8c51mpzarIVVBBQ5bimZriUE6qHagaf7u1U8daHdctS
nG/5/bjtBNUFw2PWnqTzEBDZ/+eheDGK2f34ljX/4IE71l93fVeHc0+n+iRFbjfZ3mtvHlZ0L8X+HIG/CcZdbi1fuk4mHx2XE+MAZ/xa9IGw4V
G+kTq4d5TwTVyvJnK9TFfumCX+ivhAvonn7Z2o185Edsgm5IkDDxgR3mJ9UOOmgY/Vo5jzwBpAnPGj9UNryUJTgu53pLwhhA+cYJcksVwhLHTV
yiG+Ujh5DIPpUj8tJ29f6DqR2xycTp4xi/uWBK05odJU3nKokAFHWpySYwVNMDSUlgpQJCdjCOe8tHzGS4Smx/u0IUnW/bCWO7qeMhvpYvq743
YI6xDHIVDB/tShlEeck4htSCCJjjYnOWnu63n/oCgj2ttaDk7Y29p6Wk0m7zHCQuSWgm/rmuMo/IYvIv5wmAxX5IpLlRWxjdsSrjUGVi1Mj9nC
tO0YRt11ipVmC3DcuDb1YDBlqIPYrNMJhN5RPLExuPQicX0OVxzHMpZnkKIoQmf+ia7vBPOFdWo0XiWu/wi/Ah9P7vNm5EN5dTa7y68RzTFGWe
2BA4D5ejV9NVGWhcpe6CRpcdCc38Zlp3K+V+UN/gmzOSHBoGp2wDzBO/VsaPTUDzzzea5iQbvzHToxqCpAWwVDwbx1stLQnMJvnyJt1vaMjt5X
t2tLEryWeTUZwXl/e/z47D7xSXtb2QM1562sZsuUmRrjfpCGTQYs+B74D4Q1xMvSIDTTqXUuqJLsbiKozDlHrpVWNY8wHhPqYNQcB+1C5hf1MG
O/2SKvz0fF3K6eHaycdjpJW4hKD1BOvnSkZLul6pPhc4OKJkeCezjIvQ4Yzvmzdmg5d+EhPrvjtLSp+VPTEKtLfswzsKj3yqRgIjKq+GHM0ExY
sBZusaj3mVo2OJjEL1A3ZpQhLtTPObXckGG41uY4QsMrNR7NE/uUiun5Hxia7De/4RSQ2nmtNGVrN5Ktt+K0Gq/SNgJ4ukeDWHN3rjctJ5i3nc
UawZWqcpJcEIL3MXt7bbXSaXOpNdK94ntORZnO57hvs6TEr1qGgAEV/Ou8RyIFNpWsfWUJUGXZ2CLDIcSbdfllU5TUwq2NKvz8ei/Inh/uFaMC
R7p8j5ijk1SMhLjDQaIqQjFzS2KjgdrfiSqhntFOjcfhzO1bniKjYev70865MRRH34bTzglovH2gRuzdVfmJX2wz9p1VzTL15Yp3QdzSEMObio
zaqqOhxcLvOi/sdQqfUQqBhfa2lVykMZetvvxypU/1t1y5WkX8fgxway9fUSX80KnmHtYqUj8lx4qwFbnmM6GsXAnT3pdo1rkjJDEX3vEc29Mj
qGOFVYR9XyunvCe4rFJ+3gQmDqEZjV9kRPz86/fsSRm0FE2ByNp1N4kvVRLjEDemrtnedBPnS93kP8Otjy/Zo/FOxUZUaZKa0EZsdj9Ha6qIYI
fNYfx4LR7Q5s50BYSYMF3+kxTvzlKE87DGmy+91moYS25p/0mXFaSBar16WNaqqF4/zS7ueOmuqA1TkTIN5enqQoNPRa8L5XNKy2B9NSNq7IIK
2eBajA36QZodZz40TVJ7EkGlUkHld0xsxFaFLUZP91cXLQXVqfF3L2ZJUrZbT2cHF03T78wVm/zVdLmJEvWD47qrRgQhtjFNOISICtTIUXWRp2
BXQKL8q2kQB5t0kmQsfhXMDrH54ER5giMPMU5oNOJQQ1x59ebA5zKn0v5jeOAtqAypwOmKzyrwKEv3T6q61/kk3cgjyed78bgs9i6ejtZlSUhV
iaNyuccst8vhXzmiDqVymb2LF0h7ui+fF0/3qbWLVkUUUcCwPEALRoXUd/odLybULazwBnFSkDHG6XWgSBVOEcV1QUPb86FS4Garu/O9WoMEM2
VUQT5rWDmV7cQhIZ/O8Sq1mQe174IqibjygHikokxNN860P5PgpYodqLvIN8nI7O3i9Q0RJEe0R30q9l//+X8XypTFj20WYHDq7IkAKEzvfC0a
x2U0B6s1/DHl2U1KxDEypKuRONDehfppj5xPr9EaXvu4C9zBmuVM5QoT9jRSZGdGls0vns7Tix+WwbPlJM8g6PEB+fskX6xvuSNNlBJ4vNRPe/
Nlbg1saEq9uStnyKKKCOhIe7U+geuc+vR+fWUqraQSXi/FHdUHLQsQHEHuDoY+zeknY49fKM/miDtk0SfXyyvACAC20PYeXokLgffaeVwKY4sn
EzzhGQVvYhqyIjqeKL+7WVmuTvf3+4MnUY/+2z89fvLkidPl032aF58Av+Vgl3LiLu+o8wiZdpSYqR98mVgtwefsCFlwp0ihRgkP4C6ykB/OY3
azJ/5Ja+B8j8dT4QwXzyYTd7hbOFddxC/Wo0VaUm3FSFwJ5GfN2USS6sC/Y+G5IP3ccDPN34G0M3xla65tzGwDquzszdv1VaakIiKf7lWmRZir
DK8RQz+zr01TWvNpV2tbUPupUr7VdRnSf1i+Vre7v/p528Hqz53Km5ZpmUhE4an4UfMnofHDZWeHSUErsnccOjQo/VfKpClrv+N91YuSr9HCt7
dpwvQzhS33JpWxqjJQoTo4Ehtew7UiddmGSIQwq7wduOaH3qXn8IC4IHKbTr2uxKG9bWxUuB2UhXl7SWR2HZLO0qHfRofDgcvNO//qGATnb9ic
Y/GiIVBKN4OpxX9fF+VBJZHx/FIk5lORMqjVyYjgbJkVBf2Tu32l5lw80T0JXwAVED3g1OR59TnHNTuPsltF8xL/1F2CXNhxCqWy1WNQGaylmy
KJcwQH/IpvYPGhtdA9XP20P4vnyRKc2qL6terynnujOBdXYyGNc7IeJ+12AZrm6YZ4WfqXwzuhuVCg43Swv14j4G+TAi8huCCzNASwO5ogCWyb
6Hl9rEfbGsalMnZ3VMNEeM7TwMUyC+diHWSR27gABP/P/2Kxnl+faqvzfZaJpW9MTYq3gL99/91rkNFTjDDJL3g3Kcq7OTH0RbrsSmyeHm0qSi
JnTGgR/elK7xFQnORhJgxIieGK4zt7lb+xpGNIkg1yJe1j53vFbF2q55945Z7v8S4lveChp0i2I+7M7DFqHLbTZmpjOnrQ1rld+mUoKbOL2dm7
eMMPp8/nBhgLQ33oD5GuTftsk5SNlWiBv377TmBtVWk4X3TEekPIexfv4M0VW85Z29yb5RKYNmXehHrlnbQex4/sVO7DUNlvy8WcE0Jt6+Dpxp
tHIXM8g4ZWpxP9lKXLdksLYUbVCHz+43jQ7N6a/mFni5M8vgHX8k8WV+mYWFaC4Y7nhWtCUEEg2Ppq34V7mi6uNFplhbMFby8o8rEzZ7oaZ8Vz
muM9Hd7ofG8e/3K3J260/M2C2F6AGx95nuSrjKaH9Lpl1tVJexqnBgwYaZrgsKuTdXV5pI3KXrTqZybeTKtTFvo9hvUZ/77Gsq+8CMTs8oO1XT
uc+yvN7hyfBomMVLK/NS37secxKWaCS33/6nmWcYhdRVHMQzuVYftEzUzXvsjS0oOw70q01JJKBUupxZEz8aQrjb2l4y9j6G/b164wn6ejC2fu
zYql9XnxlBe/ySYMqixJb+Akn8mnSfbz+bTuyplDxgTDtTVb+AOlVTi6WdGVAzfnrOjBVxix9Dm1O5bIvRVxiqPqsomcoei0HPsW6hIhJ13FeS
obqEMZoziXDfOPwqqxUzJqjDUGsZKpCC+MZ8pvX60Tb2UVN1SK+VSQTmihqqJ6MrgdYnOM0uo1ANAjF1BRb4UeqTnCKf4vve0zYLWtus2YqPJw
YiHLK7XNb73Q6C/r+nE3H9hXr1qzLwgX9Q5wO4r149m4EJHS820s39sGa3Ph4lREla/VczJ8HR77iejY4pbqTYWShkgY50fUpvPk9uwqXp0er2
73Ln7tjovdVu/r2zfVX9k4v6cEpZ7+OAtJTTijyyALYpCR4pLFqiRm8t69Psxp2jASi4kqHmUbGDV8TZ+dxtmnu2LMEJOFMVlCS4ElBmcRZtut
LGx1TuEtbP16mPOWWGVlctqDVuYb/eyurM5fiehlQuvz++Rmqzxk1xN3Zi8iyicvnHnFpdnXWuaROv3/XMXF27awW/JziTJA9K43pollyHPtjw
0cKX3Axwwkw+3owKR6W9GcI2w07ETOA2dmgEalaVeT9OPpStdhbqbVns4D9Z57trxt4vM9BIB5Z6oTDlwFXCsagdbkFQ9+w+z+QUDs3nvRdRfM
0d+AwScdSQwF7lOTmEjtqjwH5aWQmZoG1Szbm4IPFehZfwuhQcNhSuyixibTzOYdaJt519fCrv5UyKN65SxPEjw8U0gQU3XXxQ2RAPVaHjRjM4
LwKpdo1OK5MJarTw5oTTC4x1/2HNKwHAlp5t2+KfTRABTaBx52RAEMBP/1n//DHnDiilcssWdwmQTBaBKcfdxEHsP/PrPPjiP0hOXuGihjN7Ps
Xg7EsFWl6pFA/LZojPlaftSyh3ANPvoq4j7Tw4I0HqIHV+UZRxy+AifF8rM97VjVx4mrNY6wIkSrl4cnrO3RML3tIpfmT+NobuTPe8SvisCl7O
HCOzlCPzXBrwKMo2tmoUwE0w/0efl5olireuHOHyw/HtMwWvewr5zvXbgJ89H8IUPnJeY1xL2p5T2O1As1sr4zLO666aHplHAHlqTExu5B2Yfe
pVZbwdEQ1K9I1Cal8QlU2IIXtm7/suMxulYTE/GMBM1oltemOo3Y5bw9lsf5Z5cYnMDAn0zbdWOE7Oob2tH1yw14VYFGQ1s2X/tqb4IufS/SJS
7lEDSL+NakqPfI3Kb44frWuOuitqtQGyl3RDy7ECJ5hxq7hVhk8UyzXCmuEx/VinwGULrVTzy/cRr4dKWUC4nHWmvNSBXrhdsyrNR4XARrn1uR
6g3mRKsZua0KCea4S7GH9zmUgQKIlAKEWZMW3yrzSZmsdCJ+SyqbhiR549DrTopW+kK3u+Kzw1XlxaPf7W3VaV36cQXf0WpBc20f31Nh/0obZZ
Zjmm1/nA9p1EjHN99cND3YN+f7GmzMNq+d8b7Iuw3vLOiWd4C13mThTkITTfuMZiXbuQFXp6UTr0jRiFd2qTonCQ2wyj0SOSCwoNFGzw+zpfZJ
trACEjJwLenvB62CPI73+3RUI2IC3kx5T/xnnr/5DvKvuEW5s8fP9OFxGtI1RnfY4Xl/IOksn7Rc3txgnNk+gFk8n/oC4beUYidv7+L//V+Dmp
a5vb1Jtibh1W/xJad5bf5fg122pM/B9zY03d8WrB97bFJxWjMHH5XQenm6EknEX25TJ0ruB6zxS/H+w2sy2gNJfgjLa1XpQ+tO6sgEXG3hakLQ
OD0xY70IPB44lWC8i4hyVB+Ob1SNID5HZMmWPu9qttw54KqNVyB6kBhT0y18FTybKBF5EekHmESiGEtghQYR0dvF29YJzKw9SrHYu8cVzIFlmm
Xq1IpGjK3gq5r+BQG4Uf8ym4jB5MV38a1PdU8VRmTGtlt4t3bCr5tXu3mLxIqlYbeZ9C2pGGZPgbWE1WjfTqKfnuKpWCgPsordgJeMY2vU60MT
B+6+OZZvbMxcpesPQOyHzurz1Sw721uGI+EfbXQtZfeVWB/ipao7pUIh3nwyj2211StaOpwdKuGm+ML3H0F61bO1NvamkTvVXey6w90yqjfylH
1l719ITH51M1GKqOfBxFd6ZaOYuoU6jmlMalXmWz1yJfO9UvPtk+V4lq4ayXLl0CVW3MphF01iuwuY2IOdChcNrTQL8OYqkouLe+BnBP7/cBC/
BlY+oxVzsTgHUhouahcN+257IS8f/6p+Jnm2cjYD7MPOUF8m84Q4sOPr4Jf4r//8n/duviSRCb23pZpL8jBxPJDiuTIi0qbz0qHpXaWdxY+OWD
RG9br/GMez0YvdPD9HqfaVCIkc7b5RJ+/XtRsepuNeULXiasWP1YWqdV2IknDF1umd36hTHjp+w96DeI7kgtf1/K7qD+ihn9CrY99591daIPiT
jOntC76rPpHLwO7FOtlrzqpMrX6bxDTB0fyFablRem2yvSK40sWqoLVa9R4d3V7fKv247c0PLyyyvkpo7p9VovzrG4O1aLQPfOzBfUZDWDSfjN
ZOI+G2pk5zXbcnfchsq4/uttSVU3J1/eRUfCe0EVSHqnbawZe/S7hOCMxN4H5wv6vBblcCgsR4CDzoDj2AUE8N8UMz36k45gyctYW5TpTBttv0
Oga6enbGa6/98d7bcoxLZZxthY45mrJxo+DUwdaHj0CVSZHnxQq8ST3o3faPe/bx3HQRXyX7P62SK37fFyFkHc/H2gUxMwa4LgfLdJyUd/aymI
0hrK9XVuMJV4hZivlXfnCCLMLUiP2bWsxmCydCo3cjmUOHuYTDZb+Seebfp9W7zSpTQuScahef+M5pkPcsaP6RCuPdQlMtgcRzoxNzlem2pQKL
tJq6bb3hYAdYD7DJt5wOEWqhJFGNdi+892Q0I/2usbquq9bkuSQ667CrrqDSKmpoSskT1Bgk2OWVf2214w0oT1YG/xI+0hrxVhXRsinEpEavpP
+wNCiWBNvUw+F0YyazOuoApBGyFZjWW06T+D76WefW9sDClRrqlIEnTdJbO4egZ83A9uBgHbtjcegXb95JmKgG4nJdgCQgTqvhiifuI9uI3/pU
HOEuKi+4eAtV1nBF67mphnHWISVs8NbTh0aeD+HACLpWYdOdHapLPdV2GTlnpZzOmSqFyWsuFc/d6LpfqrFWw6MgWWtx9BNsB0ZzgPWVF8wKA9
9HurKN9zDMng2mnFwbx77NmXyzZRbU8obk2yQv79qtbhfPem74eSMJgLX1JQb9rlebrZOeY0IliJw6PWgKfwXTpkUCt9QQCqvZhOidJOQ874xz
fQjhOmPTZwdl/M3c2pd9F+SFpzfjQdkApie3QRQyYtj0NkKhCB52lFGB3qjaLRQCK1wv2l5FLxyhevRpTJLkQl/Qog0uyYNRnk6uEnPJbZP+wi
8ljuPlJi70o41X+scoXZrEUZwX8lLsPNnA6V+Sx/FK/7xhap/xv+NsnqE84ijM0wVijKpj6oT6V41W3t7CVv5j+ktlNeJNGAIzEhD5cS1+f9BE
sVBSjJzgvqEJnr/lIiRV9MNgoBCOJjC9Y9oBU0Lqn+GFfcbJMyf52yS9milWPo7YVdv0Fd+2+6G7YKTNRwISdItxNOP6u6vMnCoGtissovd5vC
xIF1m0OV+/Zut8eFQ2Lgo5/HohV88m77Aa25NsvMajgZH+oR4RdHqT6eGpp3k9RUvRlV3EcphGKzkejxPx6ePLQWq6t5UmgrxKuuny2qlA+155
Xw1cSTVVhCg8PgE3X5cw8oR2rqJ8tiQZDwW+yUmLaqtSzgIziBBe0fR825WirquQnRzxE4QOot0k3gmRvy3ZTlDQf9XkS26Flo57eUenKRn5T+
myPH6GcLjaKh8v4/ldgRB4PLzl+O55unwBl0rH+0hJkhzo1n/BldhtraFp+Y6W1JkHAy8/qs19R/APwZugvDedsodmn0Pf3mpXky103D44Iirm
hBXpbX2EoScQDo7gnrgfLDkMIsHZ6dReWqiCSXTx/K5MvtHD5ri/BoX6fo8JI4ScdDKvvDWDrX6RbSo7fRBcRey59xYhEWQx8aKVPzNvNV3F2H
EOiNOBT6jF3eXkR3De5Lg4GFsYcLQTRS6zMChlh9druxcdHp9Zs4IOud87k9cf6M/jx/47Hhs3XnKdqEzcK9UJz+GH9JJAdTlNjNkL3RJIuHTI
x8ADeSA+oz9PqQlEGqYfGuXauze4Bpga5cj5cH0ZXASbDsPrJDoUpuEBUUAEGOAZ8X50VKMCLZKzv2Iv6h0SrPTn/yvuSnfbOJLwfz/F2AgwM9
GIOpJNAtIHlMRZGHFiw1Y2u1AUYCiOJMI0yZCUZMUSsE+zD7ZPsl1Hd1d19wwp28H+kTgzfR/V1d1fffW1HVVLI9kLGkr21ctnLhXIHJch0wqy
CS4r/Qk645uvSAqpyEaOhVFFvEqGATc3u3v7ylhPZfKYqoHl392HdUfE1h9LP0glgTY1BnrPg7FmBuAWjDsjPs+5pUWNYLTZiGcAtJ+g2AcVE2
QWuA+hPJ4IUQ9SzShz4gUUSyeDk+SdHd3b2TlMBVOEqOaJqoFjmqA0Ii8TYdCSiUiPqmbe7VPG+6V2JmBnPuh8WFV0MIN1HcTHUqppz2cr2z7+
sh/1EmBnABgoLjQPs+19pZJNZhcjGw53aYo1Fk1fZ7R9w06CgNAQ7gGIJ2YrSWUKb81aF2/DZ0DQYQKrSn9yyxniA1gSNA4sB5feCTp++n7mfJ
8HeyXgETg3mm6VjWa+hVHHhW/BKReE9Fudy2Y8kSQgohllrpCwPsnjY+DxAuWEyyzD69gq4yc6GZe6NcYoKWLv1OgBqfNSBEu+xorhvkbWKSyx
n67MVEUldqWPK+MrQboIUvDBYTHvoQIaLVSI+wSPCago6iXyYfHxGYaoMnY1DcoEU/8UBVsyC/RzwCCijc/o2hz0TTKFWL7ZhocHIT7/zGwaEJ
+/t48AfboLtxe+42YyeuASwG+IB6Jl5NGDr3YV6AeKQC1AduftN+bSSu4DrfNT0Dno9Mff1dOTZtJpnk9xyXRZAOKQuTyHG6O8TJjVPNyBJnyM
5yTUGQphhi3HFu62tdy4hQezDZggf5M4QuZ+McMxpoCl8gERKHd7hkf4EOh78hUMp5UeKkeZYAdYi3+S66WaDp7OSHCkmW0mgGn9UGT04icaiK
JfwYUQtbkGSFqttAu2AnEj0zDsOoWj67xIjGCbn2ygEajAdBcjudmzPBnqoAxwooCrDi7ZSCqIDgF5jfIbzq9AFd2t6PnVxTQlvslKHA4Vqqw+
YXLi9E0/BrVjUqRJ0cClLP4AUiM23m+5oM81PFaQ47j3hUs03aMuMueZ6sAIJJBaZXAX4CjPXcPJWtqWTPhu0cmyE4DKt8jXu+jI+4tvJIu6Wb
YdJPyeNLj59voZ0gqNR8I1PFmv0C0rma+gsQCMCoZXhNweRgIdoArhyTEvzozav2oCFMfFkokN2ZbA+saLOWPBcQjONMuGKE8XKRlBRsDcES+m
k+sAem8dzb1p5iDzzMbFtkQvI2h9vWiyM2T5Ab8USB8DnEI4Z5atvAN07Wz5O5ZvihyhJHj6LZgnXDugqP7pWlhASJwK3pLLTaTsiYsp+fl6j7
SPTAAKUfoZcUVTTfu2dd39LlNaa264e4JrA5YOx7WBNWJPMo45TLU0zBL9otN2pxKsHC+AvciNwYCSw4zyeljkbN8lyOtCmsjR6HDmh5kyp479
d3zwuGjrchaC2kZNWnkVrr5kGsUKUp/mz21ZAiTupF4VR75hpH3Zf//9n9zFybfgsrD0ZwpjzxdDq19hjeXJdahN5UnuV0PJ3zGKMRA8q01W4S
5lw+GdGtGtYzqjKuAAHnSMcGC7Sg1vcWt6GxgO4o6KxJmGgGGHsrDR9NRcd+epRAyXgwkS2MGw4LmByYgJkhgjMid09mcFFw/WzkmpyW9Ml7bk
m7K64ekTI22uxriQ8qH0W7iiwvvwIi88+QderszflShtwXHkUlBEjwld7h1pn74zI4XHRk53dlJereqhApK4U08TdHH9GtXJ2eJgMilyCLt0uy
Vwcv+0Bs7MIXbPMHXrR+qovLkc9kC9MUEpZwsCsm0toDRzcDR0BOWvbMHND5I4x6W3MUVMf3JPfHoKrJUoXQTSKECRfHJmCdN7UFPwsRRx1uPy
VaBxbsITUnCySsHcgnuKzbzzO7mNuEGGp/K3nZ3eyqxWxSkayyDOZee3XvF2/sXN2y/rm7o+ubmqL29OJ+aHaZebmRnoN1fN8O3N2/mX5Wc7Yx
uduoFkI2VlXXM56il0Gef4iymKs2wxuR793jve+mynAo1KkCpDpQPGSpPKxcLI0l9ePe+dmJm7aggXZZ5N5hWaL5scPFG2d/20jHWIQ7TSA6XA
+1LDxkvM+dhxQAfHFeu9adtXxXpFYSLaK4b4mHA+kKQKwlJqQ+xVPU8QRZm3dNeZvGxuFrDDg71Cb4rM6VR6Sgn+BVobRNvOVtlDcMqx69Y4vD
b26zPEs24JH5HHwvT5GMLdH1GMIxltO9uDE1B8D8ZhOzpV76fenevDxTRVFO4E4FIAEtfn+NzrP4LRpkkOCI7RgBQsTFALcsYoKdlrZmejoNcW
TqN2Hx78wmHAV0QqDLy3YWDnnEzHvE9jUqKg/GkQAE3igBI1omoRb/JPJmN0BWJdiYg4XKv2OLGXEZkj1bc9duB8JKz9umxjsvr76kULCf6dfY
NraBav9mv8DTgZEXTUpnWy+BrzwqxTfQLZINqjTxCdCqx32c4kuz2SsRCviB/aWuBjKtQC+7Cue5o3iTrSSZSoo8PNsJ+pTrSHwIZI2MdamEsR
RATIyecOKiOq1FLq0L1TBPdpcxXN7nDW5k9khKEPo+5oYUdczizVt/llVDPbE+bJ4WkoC/o+wC/tbS2CKnwNxNqgY2X0R9mWK8WabH1pbefK6x
YW/ibePzDlQmYjPT2RywPPGPaRB5ueWTJJQRbMcsyQFuy10xwJGU1YlyB+LqT8VJ+7BqetgdMfQWtfnBkVmjREM87sC8GcFhWdXPqsF1Caq3QD
N9+B06CUq2/h6BvnhNfCjpzTjqI8tspYoIbZ/25vkvDYtqjPZpfNQrYXjjDcbhAypkHYslCw9UdUoB0RK053gEz9QD3OFUmNoo2KN5uvL1pQHi
InbnkvtOBUmcRYieMqh37SiUDH4FD8u2XM049Cem10IvUtP3qruW4Q8wZbbTbdHnPj3fXaFYOzcTvpUson5mPtKmuTmHGwHXfzmU40jbJ7ZClm
joMzm2F4YMOXficIW3T1N88VQxSHPtUeghQrNJWAj08E2ezRFqAVbfzxsTqtp8wxE+TxPAchpmqduPoU3rxcTGL9Y6sBKRZWCWHQkYHHB0VZAB
3emizCzV+S2Hilt3ZlV56WhBRPNJUrKt/AiMfrqpI9ZGV6u3X5cTBVR5nbJlWFevo4CVLbD+0ES2hqyieuHmTx/FgVZzVqwVdcf5ssmCRleSrZ
g1NLx5d7oyXH0CdnHplVKy+T5WDjsvAMp9Pwv3Cet07psZvSeh6baby9V6XkQ3Jmc0v59bu1h/GOzDlnbvVMpx2pCUdm0gda6DPuA/yiRa7v1n
qZ6xIhjhxQj19RmbaD9RZ5FMPzVlrTQhyZ2aLC3IKtaojiRB8SweWCs5ESlxVIgozbfH9NgY9wBemD8bVELW8KbHB81MElQZi3BfFRUN/xdyGB
880WhfIdzpJ3Pay1aSnzX8THNlwhNSWYh0P9wynBR+Dn1m4FS1F694+1BMO6jvHhqefknVUqPFvcaJeN74XhGVuCzi6RKL7Fj+deebQroI+ifu
t9QUqra5Vw6LQUIatYkDKO2eKSscOxoCW4SjkF3MhJp4Rw3rYIeEsZ+X8UqknliYj2paSl4VLZ2ywI8MTfaQHZtZO6ozKzdg4tEjspfafNFUrU
j7ngwxT5pkkyVX3knZ4kDB2LZTL0ahZL1fvku0E3fCwmIX2svMhI0yHCXQ8yIqIpLT/GJejUPbd5zgdamrgZxDmEa0h5J5XMabZo+dOVvl6g75
aLU245F3V5SkJBJ49eaVt7qzUfx2uZWLlSS5G7BVWL0Ws+yGWH13a1sCfCySUptbyw6WGwJEF2cpWDRx2GiRLCGdOxaukFwhXUNLhsab8Xb+9l
h9asMjLRb+/m5OLEdW7N2Sv9KttNtf440UDt7ywctnWXpKLekY3uRkggovz9OV9LrxctySLx4h8vzMuLRRPBMjSFRniHD/gMMYz/BdTKI4oxlg
PoulkG48fa6i34Nv4az5LeS7EbgFPsTR3DuFDXQIm5dta2rq28VSDHuJ5tiO11AUzRcfCbWmZXYpmVC9eKGBsRzoN0fznqaisnfk7SCy4uSCIU
ii5YGnPQkio0OFGfycP2yI/UvQSrUIXWf4LUivBxTs0kJZPtWbf48NTbqzIppCQXMiUxoV33rtrPuzdij1Tn76gCEbEiOkjw+sHJagLku8ENiG
NllAV0aXkyD5k82pDqxIlFKUr+rbIRFUnfdg+baBN+53Fj6dHyCImEAe0gQAiqr7v8gBxQMGDcHl62hqKsUukNOAuORkQb/jtNYLSglVfh3gxZ
EuSlFlM1DayonLeOfE82czQ3s+DY/N07Pt6wYhDD24Ks6bO7H0dqk4k2bRotql3dLrUvcmjDYVuLDO/WIiKTTdtE9IuPbeZoGXn/dXmqcMeVlz
U6AfzTUQwdurM8AbmOKgN+24hRKIyDKM/ZVGgDG5SVOcy6SosDP4US8XZUV6qzBF+qN4i6YsLfGlZvD3tJbMRdWDi/ywWXkAeRkHO49XNUpKpC
xCm6TIHTE1gxZHgwWQTHYvLV59l+YL6o97yOC+4Tbng/ZHpaJidPBBZ9G7T3PYVAJjQ1y+NB0LqLlfxpvI1dSpd2nTBV+mTpxgg2mqYbU7ixms
sDxLQmWzoCQ8qv7fE0o0r1spdjcDY8nYFbuwSkLKLAS5ClkU6nSuRgiQJiLPfbp+/6zEHmWLG0bpkiAwt0RMG9tQY/noc+FFP9+73RckKurzvU
NpncIMUc1lqLxAxiW7uN17XkrQAlAmuQN2NKdPSnnnTgrzmeImwdaDEXw9DF5Hez+RhZbBLGJqnA1zkanOwB1m9ADAma4QVuXkWGvF9Ak0q+oi
WQ5itYJLBd2NAMyKw5r6WplsV7MWXE6/FwAueA1oKM+SbopheJcEwVenw8O5lg6gRZgt6kzBa6xCEXkOnj+XBWL0a9q8V41RzCYWPQvL0V+C2A
Nq24qqXk/1kgx5Czm/N7qOQ0AEkQCDgxYrZ0yJTAPK+XAiTtTb3y0mtAC7SYEmvvhRmCemAipcwF66QMSmkFnYR6oLDT2mDa6AkTDXdUk9nOK6
yCfT+IrMtUGYJbRBNXX7h1ACveNNej2dW0bZbbq4T86fKkntPxyf3IQHf9vIfUdn4vnv388pfDm8On/zw8ePX04Ob10+dPvzssP2MItmujVX32
M65RiN2wL8Odcfpj5/anQbK8H02lzLa6MRvDxcQ91JMV/05VMJWWa5wsKAwVn8rz7S+Hhy9+zttwJoy1TymGIoODxWJ29Qq4bfLONnHIOkGVtZ
X9LZ5HYdrPm9MPSHp7TdLTnJrWvYB28FjYrqjzMOpLuEVl8VgEe+mdHbh4I/eDRhGqwQ5kMkEwO3rvKqYzmFZTkppGH8wQ/I9gZyP7MzQOPxtf
Nsvsqr62h6bIyg17gnVzyIjA2aJt/wf0kulN+334ZCpp/ukh8+ynv+fpcx4GigerCq8WRQ6f/foJT4rxGTJyzwP6HuOxHYVlhhH4QPZX01SFhJ
LbU1iJCIqbxige4z8VQtSyTA0koQRfMd/GRix/kBFLMUe2zeU2UlpsL80sB0VvVC/elGDMEkOS/ig3AqxuUhxk1bxYIdnRi+GyWVyCdrZZCr0Z
RWilhYK9ZG0XtCXtKSv/5gfUBfumCcgpANQ7P3b2gn+RZ1ekUSXrG6K2I9R4w66MYmeUXqmlt2gNpjfWAqcIdTYT2xl2DusRE5ShwUp0v7prX2
EJJFjGU5NZjO/4z5y74kxRl/WQqGsKyl2R7/OmyHG7MC/UD0ZcrL7YJ2Yoy0bFyZ0gQVFHqHsZ20bAr0jxTnEJuzvg4EDaYyvuZTFGDl/6Ubee
jguObQk4aMtWj65JqyuYx+I980ebJ7e3E65UjNJlxGH2azPMDsA6yCiCJCMbdjrJvlZAa3Guy3mTwVOTGWYP5nPE7GN1mMWx4itzy2xaZeRqrM
//K4bP9Pl/hWtIH/9W/t6m739Wfhfe9z8rUJ75cKGgyyb0b0FvUMWHAGj/JL/jC/xs176++1U59i4+Sje69m0J7Xzv4c7yZDGerx7f+x8PK/l1
"""
EMBEDDED["worklet.js"] = """
eNqVV0tv20YQvvtXzKUwqZclp04M2bKRwC0QtAGCBm0Phg4rcSnSprjE7tKKkfi/95tdPpaKc+jB1u68Z3ZePDuju3pzJ7ePtJHCUqXVVhqj9O
zk7Iw+llVtab4km0kq1IE2okwmdMjybUa5pV3+JA2A4D7kNiMpAM+AqGqTyYTqiqIPLPaDUsbGgcyFl5nWRUEm35WiCMSqsnimIjdWloasmuCP
0rxMHIuV+0rNTraFMKa13emQX0GfGHpfJ7n6V+nHQtrPrTv07YTIWGHzLe0kDBRa7KWV+k6arc4rq7SJYkdFpKWtdUn336gE0ZJOxV7VpT2dUC
JTURf2H1HUgM8ntM/L4CK+NpfzCYnaqj30qfIvYVnI41TjcEov6ytoeTnBv60qjdX1Fto75aauJG5X7uIIyGhakRH7qpAsK0Q9AhMZiUtiYlrd
0IKm9EnYbCa/VtF0QWcdmkYQFDeCbZabWSqM/buChMdoPpvP55fxVY+4U4eyRf16EbIZZELP9qZlYnDAtBjw7EReBqoY2SNCVW+PDQRiHmgIrs
yK68IzILVcaiyRPhJ/Bq/8xK9BiCedX7yllJ/cTGhxTm1IHmVl8VQIZvUMYGk51TjLKrFjIVsJpCfurcoUOwKJjR38rPxAGsFuCQIndF7ugC7l
gX4vlLBvzt9rLZ4j90oaiZVEvZgRrIvb2IjQ+TQvCpQUA3rZW87LgAgB+lLvA0CW77IhBCR/DsPKNB2ol11UIVf1B4d6kFznsNbdPn9kuy/ncw
QAKRamSo4QfkFZhq+I629PUj8D9loM4q48mmYU5dwy8HCqtv7QVa9pq8ZXg88PT34/X098f+kgi7WTAUAjCTRhMfkyB7qXP/OwI0KfSV4OULNC
ljubhRSsFdY4I3RzXqzp+/cGOpDGxGypN1m3N0/fIDxDik4Woa9R7gOa03VjDM7jcRuNziHWTLdU3Odrci1qA4gGRDeQqwF9IZ9k0T4LupnPUb
ExkYgn1F02bRcJy3S8YsuY/yaA3g46zXLYXmKkTcMz7TGdbK5olKKrek+VqgIX40cHi0epT8go/MLXTBYJlQpV5ObEQWGycEGj32dShwY7kWxw
b+hNgLkd9LnlsL05o3u+aY8NDc8gJhW6t9Q7gAnEbUds1JPsnYMXeIojJ9CnCMS0V1o2qNw2CjgDeMyufmYJt/3AU1rI6ZsYFNyWWyvzlCIWck
3zuJGGjJKFkR0K42R20SJxHGaLFZpHKbeFcVs7I0c8gqJ3F4Mccc3ahdxz3QTg28GMWA4Hg4+3Z5r2qC7YvgQ5nVeI0ainCP1kosU6Jv/riTdD
4oFre1UqLkMunih15TPGgSsnbUrHQePY+XoRllLbPOFs1zrhghM5bUHxMJTcgqFvSDPhXvHJWxIJGLBptA01+ZY/XnXUo/Z0NANA4vSM3E8Ynv
E4nCarVTfGYn9y07TdSV7CHQnbi+z6dUP2Skt2raNQuyg0uZ+WPkPfocc0gRjStw4cM1zG3eh31UE5Sose6n2Fjt9UnEp9BdlMlFx3vHtS8gHb
rj1IWaJQK/ROsxeYrpqwCWLJghRwoAjJRUQmgT9+pQha5Nw9U/dqzXTlUjuPYSYKoR2TDbVzcXo0ej19OH27MY3Tj4O6f8H/vwcMV5P7ZtXgkn
DOhctH1B4R75h+6bkGI49TKNxRrn+gi8MdZjzu2ZrM6/eEm9XRltDPtFc2ikER8TIYqJn4re6VzatEoqET64GHU/CPXzH8Z04Hw/jBB/oBjpf4
4TnMqu8f1q1FLtCR1zmmh9ekrgdVXSlt8c/YT1iAsItG33x1maUTjaXCfVT0i+PLhO4ZM9vUaSr1OijWlxNUp5Y7/qDS3RdRdJrUmwQfT1P+8M
O3TfAtBeb/ACleVfk=
"""


if __name__ == "__main__":
    sys.exit(main())
