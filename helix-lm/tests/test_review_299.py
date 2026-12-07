"""2.9.9: M4Singer and OpenSinger, fetched by the run itself.

Each set is one archive on its authors' Google Drive. The layouts below are the archives' own, read from them on
2026-12-07 (``m4singer/<Voice-N>#<song>/<nnnn>.wav``; ``OpenSinger/<Man|Woman>Raw/<n>_<song>/<n>_<song>_<k>.wav``).
On that day Drive stopped handing both out ("Quota exceeded"), first to whole-file requests and then to ranged
ones: the run asks a copy in a dataset repo of its own account first, and says what Drive said when it refuses."""

import json
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_review_297 import SR, _voice


def _take(path: Path, f0: float = 220.0) -> None:
    from helix_lm.audio.data import write_wave

    path.parent.mkdir(parents=True, exist_ok=True)
    write_wave(path, _voice(f0, seconds=0.4), SR)


def _m4singer_zip(folder: Path) -> Path:
    """A small archive laid out as m4singer.zip is: two singers, a song each sung by both, notes beside the takes."""
    tree = folder / "tree"
    for singer, f0 in (("Tenor-1", 140.0), ("Alto-2", 250.0)):
        for song in ("走马", "红玫瑰"):
            for take in range(2):
                _take(tree / "m4singer" / f"{singer}#{song}" / f"{take:04d}.wav", f0)
                (tree / "m4singer" / f"{singer}#{song}" / f"{take:04d}.mid").write_bytes(b"MThd")
    (tree / "m4singer" / "meta.json").write_text("[]")
    archive = folder / "m4singer.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for path in sorted(tree.rglob("*")):
            handle.write(path, path.relative_to(tree).as_posix())
    return archive


def _opensinger_tar(folder: Path) -> Path:
    """A small archive laid out as OpenSinger.tar.gz is: a man and a woman who share the number 3, a song each."""
    tree = folder / "tree"
    for group, f0 in (("ManRaw", 130.0), ("WomanRaw", 260.0)):
        for take in range(3):
            stem = tree / "OpenSinger" / group / "3_爱转角" / f"3_爱转角_{take}"
            _take(stem.with_suffix(".wav"), f0)
            stem.with_suffix(".lab").write_text("ai zhuan jiao")
    archive = folder / "OpenSinger.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(tree / "OpenSinger", "OpenSinger")
    return archive


def _known(monkeypatch, molab, name: str, archive: Path, singers: int, takes: int) -> None:
    """The program's record of a set, for the small archive of a test."""
    info = {**molab.NONCOMMERCIAL_SOURCES[name], "bytes": archive.stat().st_size, "singers": singers,
            "takes": takes, "sha256": molab.file_sha256(archive)}  # fmt: skip
    monkeypatch.setitem(molab.NONCOMMERCIAL_SOURCES, name, info)


def _from_drive(monkeypatch, molab, archive: Path, calls: list) -> None:
    """Google Drive, handing ``archive`` out."""
    import shutil

    monkeypatch.setattr(molab, "drive_answers", lambda file_id: calls.append("asked") or archive.stat().st_size)

    def download(url, target, size=0, checksum="", **more):
        calls.append(("download", url, size, checksum))
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(archive, target)
        return Path(target)

    monkeypatch.setattr(molab, "download", download)


# --------------------------------------------------------------------------------------------- names --
def test_a_take_of_each_set_is_named_by_its_singer_its_song_and_its_number():
    import helix_lm.scripts.tristream_molab as molab

    a = molab.m4singer_name(Path("m4singer/Alto-5#有一种悲伤/0025.wav"))
    b = molab.m4singer_name(Path("m4singer/Bass-2#有一种悲伤/0025.wav"))
    c = molab.m4singer_name(Path("m4singer/Alto-5#红玫瑰/0025.wav"))
    assert a.startswith("Alto-5_") and a.endswith("_0025.wav") and len({a, b, c}) == 3
    assert a.split("_")[1] == b.split("_")[1] != c.split("_")[1]  # the song, the same word for every singer
    assert a.isascii() and molab.m4singer_singer(Path(a)) == "m4singer/Alto-5"
    for other in ("m4singer/meta.json", "m4singer/Alto-5#song/0025.mid", "m4singer/readme/0001.wav",
                  "m4singer/Choir-1#song/0001.wav", "0001.wav"):  # fmt: skip
        assert molab.m4singer_name(Path(other)) is None, other

    man = molab.opensinger_name(Path("OpenSinger/ManRaw/24_想自由/24_想自由_7.wav"))
    woman = molab.opensinger_name(Path("OpenSinger/WomanRaw/24_想自由/24_想自由_7.wav"))
    assert man.startswith("Man-24_") and man.endswith("_7.wav") and woman.startswith("Woman-24_")
    assert man.isascii() and molab.opensinger_singer(Path(man)) == "opensinger/Man-24"
    assert molab.opensinger_singer(Path(woman)) == "opensinger/Woman-24"  # the two 24s are two people
    # a song with an underscore in its name keeps its singer and its phrase
    assert molab.opensinger_name(Path("OpenSinger/ManRaw/2_a_b/2_a_b_10.wav")).endswith("_10.wav")
    for other in ("OpenSinger/ManRaw/24_想自由/24_想自由_7.lab", "OpenSinger/Choir/24_x/24_x_7.wav",
                  "OpenSinger/ManRaw/x_song/x_song_1.wav", "OpenSinger/ManRaw/24_song/take.wav"):  # fmt: skip
        assert molab.opensinger_name(Path(other)) is None, other

    # each singer is heard as a man or a woman by the listenings' sums
    assert molab.voice_group("m4singer/Tenor-6") == molab.voice_group("m4singer/Bass-1") == "male"
    assert molab.voice_group("m4singer/Alto-5") == molab.voice_group("m4singer/Soprano-3") == "female"
    assert molab.voice_group("opensinger/Man-24") == "male" and molab.voice_group("opensinger/Woman-3") == "female"


def test_the_two_sets_are_licensed_sets_that_are_all_taught(tmp_path):
    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.music.regularize import ClipTags

    assert {"raw/m4singer", "raw/opensinger"} <= set(molab.NONCOMMERCIAL_FOLDERS) <= set(molab.PREPARE_FOLDERS)
    assert "M4Singer (CC BY-NC-SA 4.0)" in molab.NONCOMMERCIAL_NAMES.values()
    args = SimpleNamespace(skip=[], emilia_hours=0.0, train_on_noncommercial=True, ace_hours=0.0)
    assert {"m4singer", "opensinger"} <= set(molab.wanted_sources(tmp_path, args))
    args.skip = ["m4singer", "opensinger"]
    assert not {"m4singer", "opensinger"} & set(molab.wanted_sources(tmp_path, args))
    args.skip, args.train_on_noncommercial = [], False
    assert molab.wanted_sources(tmp_path, args) == ["vocalset"]
    # none of their singers is held out: the validation score stays of the singers it was of
    singers = [f"m4singer/Alto-{i}" for i in range(1, 8)] + [f"opensinger/Man-{i}" for i in range(60)]
    split = molab.singer_split([ClipTags(singer=s) for s in singers])
    assert set(split.values()) == {"train"}
    # the disk: both archives beside what they unpack to, and their hours prepared; nothing once they are here
    args = SimpleNamespace(skip=["m4singer", "opensinger"], emilia_hours=0.0, train_on_noncommercial=True,
                           ace_hours=0.0, teacher="none", size="ts-tiny")  # fmt: skip
    without = molab.disk_needed_gb(args, tmp_path)
    args.skip = []
    info = molab.NONCOMMERCIAL_SOURCES
    more = sum(info[n]["gb"] + info[n]["unpacked_gb"] + 0.18 * info[n]["hours"] for n in ("m4singer", "opensinger"))
    assert molab.disk_needed_gb(args, tmp_path) == pytest.approx(without + more, abs=0.01)
    for name in ("m4singer", "opensinger"):
        (tmp_path / "raw" / name).mkdir(parents=True)
        (tmp_path / "raw" / name / ".fetched").write_text("1")
    hours = 0.18 * (info["m4singer"]["hours"] + info["opensinger"]["hours"])
    assert molab.disk_needed_gb(args, tmp_path) == pytest.approx(without + hours, abs=0.01)


# --------------------------------------------------------------------------------------------- fetch --
def test_an_archive_from_google_drive_is_checked_unpacked_once_and_named(tmp_path, monkeypatch):
    import helix_lm.scripts.tristream_molab as molab

    said, calls = [], []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    archive = _m4singer_zip(tmp_path / "theirs")
    _known(monkeypatch, molab, "m4singer", archive, singers=2, takes=8)
    _from_drive(monkeypatch, molab, archive, calls)
    monkeypatch.setattr(molab, "sets_repo_has", lambda *given: pytest.fail("no --sets-repo was given"))
    folder, cache = tmp_path / "raw" / "m4singer", tmp_path / "hf" / "m4singer"
    assert molab.fetch_archive_set(folder, "m4singer", cache) == 8
    names = sorted(p.name for p in folder.glob("*.wav"))
    assert len(names) == 8 and all(n.isascii() for n in names)
    assert {molab.m4singer_singer(Path(n)) for n in names} == {"m4singer/Tenor-1", "m4singer/Alto-2"}
    # the archive is gone, and the takes count as the set on the disk
    assert not (cache / "m4singer.zip").exists() and molab.source_on_disk(folder)
    assert (folder / names[0]).stat().st_nlink == 2  # a second name, not a copy
    download = [c for c in calls if c != "asked"]
    assert len(download) == 1 and "id=1xC37E59EWRRFFLdG3aJkVqwtLDgtFNqW" in download[0][1]
    assert download[0][2] == archive.stat().st_size and download[0][3].startswith("sha256:")
    assert any("whole, from Google Drive" in line for line in said)
    assert any("m4singer: 8 takes of 2 singers" in line and "M4Singer (CC BY-NC-SA 4.0)" in line for line in said)
    # once whole it is neither asked for nor unpacked again
    calls.clear()
    assert molab.fetch_archive_set(folder, "m4singer", cache) == 8 and calls == []

    # the tar of the other set, with its men and women told apart
    archive = _opensinger_tar(tmp_path / "theirs2")
    _known(monkeypatch, molab, "opensinger", archive, singers=2, takes=6)
    _from_drive(monkeypatch, molab, archive, calls)
    folder, cache = tmp_path / "raw" / "opensinger", tmp_path / "hf" / "opensinger"
    assert molab.fetch_archive_set(folder, "opensinger", cache) == 6
    assert {molab.opensinger_singer(p) for p in folder.glob("*.wav")} == {"opensinger/Man-3", "opensinger/Woman-3"}


def test_a_set_with_singers_or_takes_missing_is_not_whole_and_is_gone_on_with(tmp_path, monkeypatch):
    import helix_lm.scripts.tristream_molab as molab

    said, calls = [], []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    archive = _m4singer_zip(tmp_path / "theirs")
    _known(monkeypatch, molab, "m4singer", archive, singers=20, takes=8)  # the archive should hold 20 singers
    _from_drive(monkeypatch, molab, archive, calls)
    folder, cache = tmp_path / "raw" / "m4singer", tmp_path / "hf" / "m4singer"
    assert molab.fetch_archive_set(folder, "m4singer", cache) == 0 and not (folder / ".fetched").exists()
    assert any(line.startswith("!! m4singer: 8 takes of 2 singers") and "it is not whole" in line for line in said)
    # what was unpacked is not fetched a second time
    calls.clear()
    assert molab.fetch_archive_set(folder, "m4singer", cache) == 0 and calls == []


def test_the_runs_own_copy_is_asked_before_google_drive_and_a_drive_archive_is_kept_there(tmp_path, monkeypatch):
    import shutil
    import sys

    import helix_lm.scripts.tristream_molab as molab

    said, calls, kept = [], [], []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    monkeypatch.setattr(molab, "token", lambda: None)
    archive = _m4singer_zip(tmp_path / "theirs")
    _known(monkeypatch, molab, "m4singer", archive, singers=2, takes=8)
    _from_drive(monkeypatch, molab, archive, calls)
    in_repo = {"has": False}
    monkeypatch.setattr(molab, "sets_repo_has", lambda repo, file: in_repo["has"])

    def keep(repo, path, name):
        assert Path(path).exists() and not any(Path(path).parent.rglob(".extracted"))  # before it is unpacked
        kept.append((repo, Path(path).name, name))
        return True

    monkeypatch.setattr(molab, "keep_in_sets_repo", keep)
    folder, cache = tmp_path / "a" / "raw" / "m4singer", tmp_path / "a" / "hf" / "m4singer"
    assert molab.fetch_archive_set(folder, "m4singer", cache, "mine/sets") == 8
    assert kept == [("mine/sets", "m4singer.zip", "m4singer")] and "asked" in calls
    assert any("is not in mine/sets yet; asking Google Drive" in line for line in said)

    # the next machine: the copy is there, and Google Drive is not asked
    in_repo["has"] = True
    monkeypatch.setattr(molab, "drive_answers", lambda file_id: pytest.fail("the copy is in the repo"))
    monkeypatch.setattr(molab, "download", lambda *given, **more: pytest.fail("the copy is in the repo"))
    hub = SimpleNamespace()

    def hf_hub_download(repo, name, repo_type=None, local_dir=None, token=None):
        assert (repo, name, repo_type) == ("mine/sets", "sets/m4singer.zip", "dataset")
        target = Path(local_dir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(hub.file, target)
        return str(target)

    hub.file = archive
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    kept.clear()
    folder, cache = tmp_path / "b" / "raw" / "m4singer", tmp_path / "b" / "hf" / "m4singer"
    assert molab.fetch_archive_set(folder, "m4singer", cache, "mine/sets") == 8
    assert kept == [] and any("whole, from mine/sets" in line for line in said)
    assert not (cache / "copy").exists()

    # a copy that is not the authors' archive is not unpacked: Google Drive is asked, and says no
    other = tmp_path / "other.zip"
    with zipfile.ZipFile(other, "w") as handle:
        handle.writestr("m4singer/Tenor-1#x/0000.wav", b"0" * 4096)
    hub.file = other

    def refuses(file_id):
        raise OSError("Google Drive answers 'Google Drive - Quota exceeded' in place of the file")

    monkeypatch.setattr(molab, "drive_answers", refuses)
    folder, cache = tmp_path / "c" / "raw" / "m4singer", tmp_path / "c" / "hf" / "m4singer"
    with pytest.raises(OSError, match="Quota exceeded"):
        molab.fetch_archive_set(folder, "m4singer", cache, "mine/sets")
    assert any("the copy there is not the authors' archive" in line for line in said)
    assert not folder.exists() or not list(folder.glob("*.wav"))
    assert "huggingface_hub" in sys.modules


def test_an_archive_that_changed_on_google_drive_is_not_taken_unread(tmp_path, monkeypatch):
    import helix_lm.scripts.tristream_molab as molab

    monkeypatch.setattr(molab, "log", lambda *parts: None)
    archive = _m4singer_zip(tmp_path / "theirs")
    _known(monkeypatch, molab, "m4singer", archive, singers=2, takes=8)
    monkeypatch.setattr(molab, "drive_answers", lambda file_id: archive.stat().st_size + 1)
    monkeypatch.setattr(molab, "download", lambda *given, **more: pytest.fail("not the archive known"))
    with pytest.raises(OSError, match="it has changed"):
        molab.fetch_archive_set(tmp_path / "raw" / "m4singer", "m4singer", tmp_path / "hf" / "m4singer")


def test_a_file_is_checked_by_its_sha256_when_one_is_known(tmp_path):
    import hashlib

    import helix_lm.scripts.tristream_molab as molab

    path = tmp_path / "a.bin"
    path.write_bytes(b"x" * 5000)
    right = hashlib.sha256(b"x" * 5000).hexdigest()
    assert molab.verify_file(path, 5000, f"sha256:{right}") is None
    assert molab.verify_file(path, 5000, "sha256:" + "0" * 64) == "sha256 mismatch"
    assert molab.verify_file(path, 5000, "") is None


def test_what_google_drive_says_when_it_refuses_is_what_the_error_says(monkeypatch, no_google_drive):
    import urllib.request

    class Answer:
        def __init__(self, status, headers, body=b""):
            self.status, self.headers, self.body = status, headers, body

        def read(self, n=-1):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *given):
            return False

    drive_answers = no_google_drive  # the program's own, which the tests' guard stands in front of
    asked = []

    def urlopen(request, timeout=0):
        asked.append((request.full_url, request.get_header("Range")))
        return answers.pop(0)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    answers = [Answer(206, {"Content-Type": "application/octet-stream", "Content-Range": "bytes 0-0/8786016380"})]
    assert drive_answers("abc") == 8786016380
    assert asked == [("https://drive.usercontent.google.com/download?id=abc&export=download&confirm=t", "bytes=0-0")]
    page = b"<html><head><title>Google Drive - Quota exceeded</title></head><body>Too many users</body></html>"
    answers = [Answer(200, {"Content-Type": "text/html; charset=utf-8"}, page)]
    with pytest.raises(OSError, match="Google Drive answers 'Google Drive - Quota exceeded' in place of the file"):
        drive_answers("abc")
    answers = [Answer(200, {"Content-Type": "application/octet-stream"})]  # the range was not honoured
    with pytest.raises(OSError, match="does not answer a ranged request"):
        drive_answers("abc")


# ------------------------------------------------------------------------------------ check and data --
def _check(tmp_path, monkeypatch, drive, *more, has=None):
    import helix_lm.scripts.tristream_molab as molab

    for name, value in (("HELIX_SESSION_HOURS", "0"), ("HF_TOKEN", ""), ("HUGGING_FACE_HUB_TOKEN", ""),
                        ("HELIX_SKIP_DISK_CHECK", "1")):  # fmt: skip
        monkeypatch.setenv(name, value)
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    monkeypatch.setattr(molab, "drive_answers", drive)
    monkeypatch.setattr(molab, "sets_repo_has", has or (lambda repo, file: pytest.fail("no --sets-repo")))
    monkeypatch.setattr(molab.time, "sleep", lambda seconds: None)
    code = molab.main(["--root", str(tmp_path), "--hf-repo", "", "--emilia-hours", "0", "--ace-hours", "0",
                       "--skip", "vocalset", "slakh2100", "dagstuhl-choirset", "esmuc", "gtsinger", "--size",
                       "ts-tiny", "--teacher", "none", "--backend", "own", "--stage", "check", "--no-rehearsal",
                       "--train-on-noncommercial", "--retries", "0", *more])  # fmt: skip
    return code, "\n".join(said)


def test_the_check_asks_for_each_archive_and_stops_with_what_to_do_when_drive_refuses(tmp_path, monkeypatch):
    import helix_lm.scripts.tristream_molab as molab

    sizes = {info["drive"]: info["bytes"] for info in molab.NONCOMMERCIAL_SOURCES.values() if "drive" in info}
    assert len(sizes) == 2
    code, text = _check(tmp_path / "a", monkeypatch, lambda file_id: sizes[file_id])
    assert code == 0, text[-2000:]
    assert "check: m4singer answers (m4singer.zip, 9 GB on its authors' Google Drive; no --sets-repo" in text
    assert "check: opensinger answers (OpenSinger.tar.gz, 14 GB" in text

    def refuses(file_id):
        raise OSError("Google Drive answers 'Google Drive - Quota exceeded' in place of the file")

    code, text = _check(tmp_path / "b", monkeypatch, refuses)
    assert code == 2 and not (tmp_path / "b" / "markers" / "check").exists()
    assert "Quota exceeded" in text and "--skip m4singer" in text and "sets/m4singer.zip" in text
    assert "--skip opensinger" in text and "https://github.com/M4Singer/M4Singer" in text
    # with the run's own copy in its repo, Google Drive is not asked at all
    code, text = _check(tmp_path / "c", monkeypatch, refuses, "--sets-repo", "mine/sets", has=lambda repo, file: True)
    assert code == 0 and "check: m4singer answers (m4singer.zip, 9 GB, the copy in mine/sets)" in text
    # a copy of one only: the other is asked of Drive
    code, text = _check(tmp_path / "d", monkeypatch, lambda file_id: sizes[file_id], "--sets-repo", "mine/sets",
                        has=lambda repo, file: file == "m4singer.zip")  # fmt: skip
    assert code == 0 and "opensinger answers (OpenSinger.tar.gz, 14 GB on its authors' Google Drive; a copy goes "\
        "to mine/sets once it is here)" in text  # fmt: skip
    # a file of another size there is not the archive this program knows
    code, text = _check(tmp_path / "e", monkeypatch, lambda file_id: 5)
    assert code == 2 and "the file there is 5 bytes" in text
    # skipped sets are not asked for
    code, text = _check(tmp_path / "f", monkeypatch, lambda file_id: pytest.fail("skipped"), "--skip", "vocalset",
                        "slakh2100", "dagstuhl-choirset", "esmuc", "gtsinger", "m4singer", "opensinger")  # fmt: skip
    assert code == 0, text[-1500:]


def test_the_data_stage_fetches_the_two_sets_and_waits_for_one_that_is_not_whole(tmp_path, monkeypatch):
    import helix_lm.scripts.tristream_molab as molab

    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setattr(molab, "token", lambda: None)
    monkeypatch.setattr(molab, "DATA_RETRY_MINUTES", (0,))
    said, asked = [], []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    whole = {"m4singer": True, "opensinger": False}

    def fetch(folder, name, cache, sets_repo=""):
        asked.append((name, Path(folder).name, Path(cache).parent.name, sets_repo))
        if not whole[name]:
            raise OSError("Google Drive answers 'Google Drive - Quota exceeded' in place of the file")
        _take(Path(folder) / ("Tenor-1_0a1b2c3d_0000.wav" if name == "m4singer" else "Man-3_0a1b2c3d_0.wav"))
        return 1

    monkeypatch.setattr(molab, "fetch_archive_set", fetch)
    args = SimpleNamespace(root=str(tmp_path), max_gb=50.0, emilia_hours=0.0, include_research=False, hf_repo="",
                           skip=["vocalset", "slakh2100", "dagstuhl-choirset", "esmuc", "gtsinger"],
                           data_attempts=1, train_on_noncommercial=True, ace_hours=0.0,
                           sets_repo="mine/sets")  # fmt: skip
    with pytest.raises(RuntimeError, match="sources not whole yet: opensinger"):
        molab.stage_data(args)
    assert asked == [("m4singer", "m4singer", "hf", "mine/sets"), ("opensinger", "opensinger", "hf", "mine/sets")]
    assert any("M4Singer (CC BY-NC-SA 4.0), OpenSinger (CC BY-NC-SA) trained on" in line for line in said)
    assert any("opensinger: not fetched (OSError: Google Drive answers" in line for line in said)
    assert json.loads((tmp_path / "data_found.json").read_text()) == {"m4singer": 1}
    whole["opensinger"] = True
    molab.stage_data(args)
    assert (tmp_path / "markers" / "data").exists() and molab.missing_sources(tmp_path, args) == []


def test_the_rehearsal_prepares_and_trains_on_takes_named_as_the_two_sets_name_them(tmp_path, monkeypatch):
    import helix_lm.scripts.tristream_molab as molab

    for name, value in (("HELIX_SESSION_HOURS", "0"), ("HELIX_REHEARSAL_SECONDS", "1"), ("HELIX_FORCE_BF16", "1"),
                        ("HELIX_SKIP_DISK_CHECK", "1"), ("HELIX_ALLOW_CPU", "1"),
                        ("HELIX_LISTEN_JUDGE", "encoder")):  # fmt: skip
        monkeypatch.setenv(name, value)
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    sizes = {info["drive"]: info["bytes"] for info in molab.NONCOMMERCIAL_SOURCES.values() if "drive" in info}
    monkeypatch.setattr(molab, "drive_answers", lambda file_id: sizes[file_id])
    common = ["--root", str(tmp_path), "--hf-repo", "", "--emilia-hours", "0", "--ace-hours", "0", "--skip",
              "vocalset", "slakh2100", "dagstuhl-choirset", "esmuc", "gtsinger", "--size", "ts-tiny", "--batch",
              "4", "--loader-mode", "thread", "--loader-workers", "2", "--clip-seconds", "4", "--teacher", "none",
              "--backend", "own", "--stage", "check", "--train-on-noncommercial"]  # fmt: skip
    assert molab.main(common) == 0, "\n".join(said)[-3000:]
    text = "\n".join(said)
    assert "every training stage ran, saved and resumed" in text
    assert "preparing raw/m4singer: 2 files" in text and "preparing raw/opensinger: 2 files" in text
    assert "48 clips accepted" in text  # the 44 of a rehearsal and two takes of each set
    assert not (tmp_path / "rehearsal").exists()
