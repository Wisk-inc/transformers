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


if __name__ == "__main__":
    sys.exit(main())
