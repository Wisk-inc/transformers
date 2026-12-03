# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What the B300 run of 2.9.2 showed. The singer adversary ran away after step 7,645 and every score after it was
worse (bounded now). The Hub's storage filled with old versions of the checkpoints until every push was refused
(they are deleted now). A run whose later steps went wrong could only go on from them (--from-best now)."""

import copy
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HELIX_TINY_PRETRAINED", "1")
os.environ.setdefault("HELIX_ALLOW_CPU", "1")

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

import helix_lm.scripts.tristream_molab as molab  # noqa: E402
from helix_lm.audio import MelCodec  # noqa: E402
from helix_lm.audio.data import synthetic_voice, write_wave  # noqa: E402
from helix_lm.music.regularize import ACCENTS, AccentAdversary, GradientReversal, confusion_loss  # noqa: E402
from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging, noise_features, source_features  # noqa: E402

SR = 24000


# ------------------------------------------------------------------------------------------- the adversary --
def test_the_head_learns_from_features_it_cannot_move_and_the_features_only_from_the_pull():
    torch.manual_seed(0)
    head = nn.Linear(8, 5)
    features = torch.randn(6, 8, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3, 4, 0])
    confusion_loss(head, features, labels, 0.1).backward()
    # the head: exactly the gradient of its cross-entropy on the features as they are
    twin = copy.deepcopy(head)
    twin.zero_grad()
    F.cross_entropy(twin(features.detach()), labels).backward()
    assert torch.allclose(head.weight.grad, twin.weight.grad, atol=1e-6)
    assert torch.allclose(head.bias.grad, twin.bias.grad, atol=1e-6)
    # the features: only scale times the pull towards the batch's shared guess, read through the head held still
    again = features.detach().clone().requires_grad_(True)
    guess = F.linear(again, head.weight.detach(), head.bias.detach()).log_softmax(-1)
    shared = guess.exp().mean(0).detach()
    (0.1 * (shared * (shared.log() - guess)).sum(-1).mean()).backward()
    assert torch.allclose(features.grad, again.grad, atol=1e-6)


def test_the_pull_stops_once_the_features_say_nothing():
    torch.manual_seed(0)
    head = nn.Linear(8, 5)
    same = torch.randn(1, 8).repeat(4, 1).requires_grad_(True)       # every row the same: nothing to tell apart
    confusion_loss(head, same, torch.tensor([0, 1, 2, 3]), 0.1).backward()
    assert same.grad.abs().max() < 1e-6


def test_the_old_adversary_ran_away_and_the_new_one_does_not():
    # a trunk with room the task does not use, as a 768M trunk has. Through gradient reversal it makes the head
    # ever more sure of the wrong singer: the features grow without end and the task pays (the B300 run: the
    # singer adversary from 3 to 400, the flow loss up with it). With the bounded one the task is not touched
    torch.manual_seed(0)
    singers, width, clips = 64, 32, 512
    labels = torch.randint(0, singers, (clips,))
    inputs = torch.randn(clips, width) + F.one_hot(labels, singers).float() @ torch.randn(singers, width)
    after = {}
    for kind in ("reversal", "bounded"):
        torch.manual_seed(1)
        trunk = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, width))
        head = nn.Linear(width, singers)
        optimizer = torch.optim.AdamW([*trunk.parameters(), *head.parameters()], lr=3e-3, weight_decay=0.0)
        for _ in range(3000):
            pick = torch.randint(0, clips, (64,))
            hidden = trunk(inputs[pick])
            task = F.mse_loss(hidden[:, :8], inputs[pick, :8])         # the task needs 8 of the 32 numbers
            if kind == "reversal":
                adversary = F.cross_entropy(head(GradientReversal.apply(hidden, 0.1)), labels[pick])
            else:
                adversary = confusion_loss(head, hidden, labels[pick], 0.1)
            (task + 0.1 * adversary).backward()
            optimizer.step()
            optimizer.zero_grad()
        with torch.no_grad():
            hidden = trunk(inputs)
            after[kind] = (float(F.mse_loss(hidden[:, :8], inputs[:, :8])), float(hidden.norm(dim=1).mean()),
                           float(F.cross_entropy(head(hidden), labels)))  # fmt: skip
    assert after["reversal"][2] > 50 and after["reversal"][1] > 1000, after   # ran away
    assert after["bounded"][2] < 10 and after["bounded"][1] < 500, after       # did not
    assert after["bounded"][0] < 0.05 and after["bounded"][0] < after["reversal"][0], after


def test_an_accent_that_is_not_known_teaches_nothing():
    torch.manual_seed(0)
    adversary = AccentAdversary(16, len(ACCENTS), 0.1)
    content = torch.randn(4, 10, 16, requires_grad=True)
    unknown = torch.full((4,), ACCENTS.index("unknown"))
    loss = adversary(content, unknown)
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert float(content.grad.abs().max()) == 0.0
    assert all(float(p.grad.abs().max()) == 0.0 for p in adversary.parameters())
    adversary.zero_grad()
    known = adversary(content, torch.tensor([0, 1, 2, 0]))            # two clips with an accent: they teach
    assert float(known.detach()) > 0
    known.backward()
    assert float(adversary.head[0].weight.grad.abs().max()) > 0


def test_the_singing_model_reports_bounded_adversaries_and_trains_both_heads():
    torch.manual_seed(0)
    config = TriStreamConfig.named("ts-tiny")
    model = TriStreamForSinging(config)
    b, t, length = 3, 32, 7
    f0 = torch.where(torch.rand(b, t) > 0.2, 220.0 * (torch.rand(b, t) + 0.5), torch.zeros(b, t))
    frames = torch.randn(b, t, config.frame_dim)
    batch = {
        "source": source_features(f0, torch.rand(b, t)), "noise": noise_features(frames), "frames": frames,
        "phonemes": torch.randint(0, config.num_phonemes, (b, length)), "speaker": torch.randn(b, config.speaker_dim),
        "singer": torch.tensor([1, 2, 1]), "accent": torch.tensor([0, 3, 4]), "f0_hz": f0,
    }  # fmt: skip
    losses = model(batch)
    assert torch.isfinite(losses["singer_adv"]) and torch.isfinite(losses["accent_adv"])
    losses["total"].backward()
    assert model.singer_head.weight.grad.abs().sum() > 0
    assert model.accent_adversary.head[0].weight.grad.abs().sum() > 0


# ----------------------------------------------------------------------------------- old versions on the Hub --
def stored(oid, gb, minutes):
    return SimpleNamespace(file_oid=oid, size=int(gb * 1e9), filename=f"{oid}.pt",
                           pushed_at=datetime.now(timezone.utc) - timedelta(minutes=minutes))  # fmt: skip


class StoredHub:
    """The Hub as the clean-up sees it: what each branch holds, and every version stored."""

    def __init__(self, heads, versions, refs=None):
        self.heads, self.versions, self.deleted = heads, versions, []
        self.refs = refs or SimpleNamespace(branches=[SimpleNamespace(target_commit="main-commit")], tags=[],
                                            converts=[], pull_requests=[])  # fmt: skip

    def list_repo_refs(self, repo, include_pull_requests=False):
        return self.refs

    def repo_info(self, repo, revision=None, files_metadata=False):
        files = [SimpleNamespace(rfilename="README.md", lfs=None)]
        files += [SimpleNamespace(rfilename=name, lfs={"sha256": sha, "size": 1})
                  for name, sha in self.heads[revision].items()]  # fmt: skip
        return SimpleNamespace(siblings=files)

    def list_lfs_files(self, repo):
        return iter(self.versions)

    def permanently_delete_lfs_files(self, repo, files):
        files = list(files)
        self.deleted += [f.file_oid for f in files]
        self.versions = [v for v in self.versions if v not in files]


@pytest.fixture
def said(monkeypatch):
    lines = []
    monkeypatch.setattr(molab, "log", lambda *parts: lines.append(" ".join(map(str, parts))))
    return lines


def test_old_versions_go_and_the_files_in_use_stay(said):
    hub = StoredHub({"main-commit": {"latest.pt": "new", "best.pt": "best"}},
                    [stored("new", 13, 5), stored("best", 3.5, 300), stored("old", 13, 60), stored("older", 13, 120),
                     stored("young", 13, 3), stored("mine", 13, 40)])  # fmt: skip
    freed = molab.free_old_versions(hub, "me/model", keep={"mine"})
    assert sorted(hub.deleted) == ["old", "older"] and freed == int(26e9)
    assert any("2 old versions" in line and "26.0 GB" in line for line in said)
    # the files of the push under way, and one pushed minutes ago (another machine may be about to commit it), stay
    assert {v.file_oid for v in hub.versions} == {"new", "best", "young", "mine"}
    assert molab.free_old_versions(hub, "me/model", keep={"mine"}) == 0


def test_a_file_another_branch_or_a_pull_request_holds_stays():
    refs = SimpleNamespace(branches=[SimpleNamespace(target_commit="a")], tags=[SimpleNamespace(target_commit="b")],
                           converts=[], pull_requests=[SimpleNamespace(target_commit="c")])  # fmt: skip
    hub = StoredHub({"a": {"latest.pt": "x"}, "b": {"latest.pt": "tagged"}, "c": {"latest.pt": "proposed"}},
                    [stored(oid, 1, 90) for oid in ("x", "tagged", "proposed", "gone")], refs)  # fmt: skip
    molab.free_old_versions(hub, "me/model")
    assert hub.deleted == ["gone"]


def test_a_listing_that_is_not_read_right_deletes_nothing(said):
    # a file the repo holds that is not among the stored ones: the two listings do not name files the same way,
    # and everything would look old
    hub = StoredHub({"main-commit": {"latest.pt": "sha-a"}}, [stored("oid-a", 13, 90), stored("oid-b", 13, 90)])
    assert molab.free_old_versions(hub, "me/model") == 0 and hub.deleted == []
    assert any("not read right" in line for line in said)
    hub = StoredHub({"main-commit": {"latest.pt": ""}}, [stored("old", 13, 90)])   # no sha256 in the listing
    assert molab.free_old_versions(hub, "me/model") == 0 and hub.deleted == []


def test_the_clean_up_never_stops_a_push(said):
    class Broken(StoredHub):
        def list_lfs_files(self, repo):
            raise ConnectionError("reset by peer")

    assert molab.free_old_versions(Broken({"main-commit": {}}, []), "me/model") == 0
    assert any("old versions not deleted (ConnectionError" in line for line in said)
    assert molab.free_old_versions(SimpleNamespace(), "me/model") == 0       # a huggingface_hub without the calls


class FullHub(StoredHub):
    """A Hub whose storage is full until the old versions are deleted, as on the B300 run."""

    def __init__(self, events):
        super().__init__({"main-commit": {}}, [stored("old-latest", 13, 45), stored("old-backup", 13, 45)])
        self.events, self.read, self.squashed = events, {}, 0

    def create_repo(self, *args, **kwargs):
        pass

    def create_commit(self, repo, operations, commit_message):
        if any(v.file_oid.startswith("old-") for v in self.versions):  # full while the old versions are stored
            self.events.append("refused")
            raise RuntimeError("Bad request: storage limit reached for this private repository")
        for op in operations:
            source = op.path_or_fileobj
            self.read[op.path_in_repo] = source if isinstance(source, bytes) else Path(source).read_bytes()
        sha = {op.path_in_repo: op.upload_info.sha256.hex() for op in operations if op.path_in_repo.endswith(".pt")}
        self.heads["main-commit"] = sha
        self.versions += [stored(s, 0.001, 0) for s in sha.values()]
        self.events.append("committed")

    def get_paths_info(self, repo, paths):
        return [SimpleNamespace(path=p, size=len(self.read[p]), lfs=None) for p in paths if p in self.read]

    def hf_hub_download(self, repo, name, local_dir, **kwargs):
        path = Path(local_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.read[name])
        return str(path)

    def super_squash_history(self, repo):
        self.squashed += 1

    def permanently_delete_lfs_files(self, repo, files):
        super().permanently_delete_lfs_files(repo, files)
        self.events.append("freed")


def test_a_push_frees_the_old_versions_before_it_commits(tmp_path, monkeypatch, said):
    monkeypatch.setattr(molab, "token", lambda: "hf_x")
    monkeypatch.setattr(molab.time, "sleep", lambda seconds: None)
    molab.save_checkpoint({"step": 7, "hours": 1.0, "w": torch.ones(100)}, tmp_path / "codec" / "codec.pt")
    events = []
    hub = FullHub(events)
    monkeypatch.setattr(molab, "hub_api", lambda: hub)
    args = SimpleNamespace(root=str(tmp_path), hf_repo="me/model", size="ts-tiny", public=False, no_squash=False,
                           push_every_hours=1.0, speech_share_start=0.5, speech_share_end=0.1)  # fmt: skip
    assert molab.hub_push(args, force=True) is True, "\n".join(said)
    assert events[:2] == ["freed", "committed"] and sorted(hub.deleted) == ["old-backup", "old-latest"]
    assert hub.squashed == 1
    # with the history kept (--no-squash) the old versions are part of it, and stay
    keep = FullHub([])
    monkeypatch.setattr(molab, "hub_api", lambda: keep)
    args.no_squash = True
    assert molab.hub_push(args, force=True) is False and keep.deleted == []


# ------------------------------------------------------------------------------------- going back to best.pt --
def checkpoint(path, step, mark, **more):
    molab.save_checkpoint({"model": {"w": torch.full((3,), float(mark))}, "speaker": {"w": torch.zeros(2)},
                           "step": step, "hours": step / 1000, **more}, path, backup=False)  # fmt: skip
    return molab.load_checkpoint(path, torch.device("cpu"), "test")


def test_going_back_to_best_happens_once_and_only_when_there_is_somewhere_to_go(tmp_path, said):
    run = tmp_path / "runs" / "ts-tiny"
    latest = checkpoint(run / "latest.pt", 17700, 1.0, units_id="u1")
    best_file = run / "best.pt"
    on = SimpleNamespace(from_best=True)
    cpu = torch.device("cpu")
    assert molab.best_to_go_on_from(SimpleNamespace(from_best=False), latest, best_file, cpu) is None
    assert molab.best_to_go_on_from(on, None, best_file, cpu) is None             # a new run: nothing to go back on
    assert molab.best_to_go_on_from(on, latest, best_file, cpu) is None           # no best.pt
    assert any("no best.pt to go back to" in line for line in said)
    checkpoint(best_file, 7645, 2.0, units_id="u1", averaged=True, score=0.1047)
    kept = molab.best_to_go_on_from(on, latest, best_file, cpu)
    assert kept["step"] == 7645 and float(kept["model"]["w"][0]) == 2.0
    # once per run: a run that went back goes on from latest.pt after a fault or a new start
    assert molab.best_to_go_on_from(on, {**latest, "restarted_from": 7645}, best_file, cpu) is None
    assert molab.best_to_go_on_from(on, {**latest, "step": 7645}, best_file, cpu) is None  # best is the newest
    assert molab.best_to_go_on_from(on, {**latest, "units_id": "u2"}, best_file, cpu) is None
    best_file.write_bytes(b"not a checkpoint")                                     # a best.pt that does not load
    assert molab.best_to_go_on_from(on, latest, best_file, cpu) is None


def test_a_stage_that_ended_early_opens_again_for_going_back_once(tmp_path):
    root = tmp_path
    run = root / "runs" / "ts-tiny"
    molab.save_checkpoint({"step": 900, "hours": 2.0, "finished_at": 5.0}, run / "latest.pt", backup=False)
    molab.save_checkpoint({"step": 300, "hours": 0.7}, run / "best.pt", backup=False)
    molab.mark(root, "train")
    args = SimpleNamespace(size="ts-tiny", train_hours=5.0, from_best=False)
    assert molab.complete(root, "train", args)                     # it ended early by its own choice: done
    args.from_best = True
    assert not molab.complete(root, "train", args)                 # going back to best.pt: it opens again
    molab.save_checkpoint({"step": 950, "hours": 2.1, "finished_at": 5.0, "restarted_from": 300}, run / "latest.pt",
                          backup=False)  # fmt: skip
    assert molab.complete(root, "train", args)                     # once


def tiny_run(tmp_path) -> Path:
    """A run as the stages leave it, small: the tiny stand-in codec and prepared takes of four singers."""
    root = tmp_path / "run"
    codec = MelCodec.tiny(64)
    molab.save_checkpoint({**codec.state(), "step": 1, "hours": 0.0}, root / "codec" / "codec.pt")
    folder = root / "prepared" / "raw_vocalset"
    folder.mkdir(parents=True)
    clips = []
    for singer in ("f2", "f1", "m1", "f4"):
        for i, technique in enumerate(("belting", "plain")):
            stem = f"{singer}_take{i}_{technique}"
            wave = 0.5 * synthetic_voice(1.6, SR, f0=180.0 + 40 * i, seed=len(clips))
            write_wave(folder / f"{stem}.vocal.wav", wave, SR)
            clips.append({"path": f"FULL/{singer}/{technique}/{stem}.wav", "accepted": True,
                          "tags": {"singer": f"vocalset/{singer}", "technique": technique, "f0_high": 300.0,
                                   "f0_low": 150.0, "accent": "unknown", "domain": "singing"}})  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps({"clips": clips}))
    for stage in ("setup", "check", "data", "prepare", "codec", "refiner", "air", "teacher"):
        molab.mark(root, stage)
    return root


def train(root, hours, *more):
    return molab.main(["--root", str(root), "--hf-repo", "", "--emilia-hours", "0", "--allow-cpu", "--size",
                       "ts-tiny", "--batch", "2", "--loader-mode", "thread", "--loader-workers", "1", "--backend",
                       "pretrained", "--codec-hours", "0", "--refiner-hours", "0", "--clip-seconds", "2",
                       "--train-hours", str(hours), "--val-clips", "2", "--stage", "train", *more])  # fmt: skip


def test_a_run_goes_on_from_best_pt_with_fresh_moments_and_never_back_to_the_steps_left_behind(
    tmp_path, monkeypatch, said
):
    monkeypatch.setattr(molab, "SAVE_SECONDS", 0.5)
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    root = tiny_run(tmp_path)
    run = root / "runs" / "ts-tiny"
    assert train(root, 0.002) == 0, "\n".join(said[-20:])
    latest = torch.load(run / "latest.pt", map_location="cpu")
    assert latest["step"] > 2 and latest.get("optimizer")
    # the best.pt of an early step, marked so that it can be told apart from what was trained after it
    weights = {k: v.clone() for k, v in latest["ema_model"].items()}
    weights["flow_out.bias"] = torch.full_like(weights["flow_out.bias"], 0.125)
    molab.save_checkpoint({"model": weights, "speaker": latest["ema_speaker"], "averaged": True, "step": 2,
                           "config": latest["config"], "hours": 0.0001, "score": 0.25,
                           **({"units_id": latest["units_id"]} if latest.get("units_id") else {})},
                          run / "best.pt", backup=False)  # fmt: skip
    said.clear()
    # the hours asked for are the ones trained so far and a few seconds more: on a busy machine the first call's
    # few steps can take most of a fixed 0.006 h, and the second would then train no step at all
    assert train(root, float(latest["hours"]) + 0.004, "--from-best") == 0, "\n".join(said[-20:])
    assert any("going on from best.pt, the averaged weights of step 2" in line for line in said), "\n".join(said)
    assert any("kept as the backup" in line for line in said)
    # best.pt's weights are scored on the clips here first: that is the score to beat, not the one it was kept with
    assert any("best.pt scores" in line and "the score to beat is" in line for line in said), "\n".join(said)
    backup = torch.load(run / "latest.backup.pt", map_location="cpu")
    after = torch.load(run / "latest.pt", map_location="cpu")
    # the backup is best.pt's weights as they were gone back to, never the steps left behind
    assert backup["step"] == latest["step"] and backup["restarted_from"] == 2
    assert torch.equal(backup["model"]["flow_out.bias"], weights["flow_out.bias"])
    assert torch.equal(backup["ema_model"]["flow_out.bias"], weights["flow_out.bias"])
    assert after["step"] > latest["step"] and after["restarted_from"] == 2
    assert molab.checkpoint_meta(run / "latest.pt")["restarted_from"] == 2
    # the patience starts again: the scores taken after going back are the only recent ones
    assert after.get("recent_scores", []) == [] or len(after["recent_scores"]) <= 3
    # a new start with the flag still on goes on from latest.pt, not from best.pt again
    said.clear()
    assert train(root, float(after["hours"]) + 0.004, "--from-best") == 0, "\n".join(said[-20:])
    assert any("went back to best.pt (step 2) before" in line for line in said), "\n".join(said[-20:])
    assert not any("going on from best.pt" in line for line in said)
    assert torch.load(run / "latest.pt", map_location="cpu")["step"] > after["step"]
