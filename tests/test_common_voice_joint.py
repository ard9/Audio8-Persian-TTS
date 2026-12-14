"""Common Voice parts, language tags, the joint Persian + Kurdish manifests, and starting a run
from another run's checkpoint (the v3 experiment notebooks)."""

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file

import fa_tools as fa
from fake_hub import FakeHfApi

TAR = "audio/fa/train/fa_train_0.tar"
SPEAKERS = {f"{c * 40}": n for c, n in zip("abcde", (9, 3, 1, 4, 5))}  # client_id -> clips
HELD_OUT_SPEAKER = "e" * 40  # also in dev.tsv: must be dropped
HELD_OUT_SENTENCE = "جمله آزمون مشترک"  # also in test.tsv: must be dropped


def _cv_rows():
    rows = []
    for client, count in SPEAKERS.items():
        for i in range(count):
            up, down = (1, 0) if (client[0] == "d" and i == 0) else (2 + i % 2, 1 if (client[0] == "a" and i == 1) else 0)
            sentence = HELD_OUT_SENTENCE if (client[0] == "a" and i == 2) else f"گوینده {client[0]} جمله {i}"
            rows.append({"client_id": client, "path": f"common_voice_fa_{client[0]}{i}.mp3", "sentence": sentence,
                         "up_votes": str(up), "down_votes": str(down)})
    return rows


def _tsv(rows):
    header = ["client_id", "path", "sentence_id", "sentence", "sentence_domain", "up_votes", "down_votes",
              "age", "gender", "accents", "variant", "locale", "segment"]
    lines = ["\t".join(header)]
    for row in rows:
        lines.append("\t".join(row.get(h, "") for h in header))
    return "\n".join(lines) + "\n"


def _install_fake_cv(monkeypatch):
    previous = fa._download
    monkeypatch.setitem(fa.DATASETS, "cv_fa", {**fa.DATASETS["cv_fa"], "subparts": 2, "max_per_speaker": 6, "ref_speakers": 2})
    fa._CV_SELECTIONS.clear()
    monkeypatch.setattr(fa, "_list_source_files", lambda repo: [TAR, "audio/fa/dev/fa_dev_0.tar", "transcript/fa/train.tsv"])

    def fake_download(repo, filename, target_dir):
        if repo != "fsicoli/common_voice_17_0":
            return previous(repo, filename, target_dir)
        target = Path(target_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if filename == "transcript/fa/train.tsv":
            target.write_text(_tsv(_cv_rows()), "utf-8")
        elif filename == "transcript/fa/dev.tsv":
            target.write_text(_tsv([{"client_id": HELD_OUT_SPEAKER, "path": "x.mp3", "sentence": "دیگر"}]), "utf-8")
        elif filename == "transcript/fa/test.tsv":
            target.write_text(_tsv([{"client_id": "f" * 40, "path": "y.mp3", "sentence": HELD_OUT_SENTENCE}]), "utf-8")
        elif filename == TAR:
            rng = np.random.default_rng(3)
            with tarfile.open(target, "w") as handle:
                for row in _cv_rows():
                    silence = np.zeros(16000, dtype=np.float32)  # 1 s of silence on each side, trimmed away
                    voice = (rng.standard_normal(int(rng.uniform(3.5, 5) * 16000)) * 0.1).astype(np.float32)
                    buffer = io.BytesIO()
                    sf.write(buffer, np.concatenate([silence, voice, silence]), 16000, format="WAV")
                    data = buffer.getvalue()  # WAV bytes under an .mp3 name: decoding goes by content
                    info = tarfile.TarInfo(f"fa_train_0/{row['path']}")
                    info.size = len(data)
                    handle.addfile(info, io.BytesIO(data))
        else:
            raise FileNotFoundError(filename)
        return target

    monkeypatch.setattr(fa, "_download", fake_download)


def _rows(work, prefix):
    out = []
    for manifest in sorted((work / "shards").glob(f"{prefix}*.jsonl")):
        out.extend(json.loads(l) for l in manifest.read_text("utf-8").splitlines() if l.strip())
    return out


def _items(*paths):
    return [json.loads(l) for p in paths for l in Path(p).read_text("utf-8").splitlines() if l.strip()]


def test_common_voice_tags_and_joint_manifests(fake_env, audio8_repo, tmp_path, monkeypatch):
    base, work, cache = fake_env
    _install_fake_cv(monkeypatch)
    api = FakeHfApi(tmp_path / "hub")
    hub_fa = fa.HubStore("me/fa-codes", "me/fa-training", api=api)
    hub_ckb = fa.HubStore("me/ckb-codes", "me/ckb-training", api=api, data_private=True, data_card=fa.DATA_CARD_CKB)
    plan_fa = {"mana": 1, "cv_fa": 99}
    plan_ckb = {"ckb_tts4all": 2}

    assert fa.dataset_files("cv_fa") == [f"{TAR}|0", f"{TAR}|1"]  # only the train split, 2 sub-parts
    fa.prepare_all(base, work, cache / "fa", plan_fa, fa.PrepOptions(max_seconds=10), hub=hub_fa)
    fa.prepare_all(base, work, cache / "ckb", plan_ckb, fa.PrepOptions(max_seconds=10, only_high_quality=False), hub=hub_ckb)
    assert {p.name for p in (cache / "fa" / "shards").glob("cv_fa*.tar")} == {
        "cv_fa__fa_train_0_p00.tar", "cv_fa__fa_train_0_p01.tar"}

    cv = _rows(work, "cv_fa")
    speakers = {r["speaker"] for r in cv}
    hidden = {"cv" + fa._short_hash(c) for c in SPEAKERS}
    assert speakers <= hidden and all(s.startswith("cv") and len(s) == 12 for s in speakers)
    assert "cv" + fa._short_hash(HELD_OUT_SPEAKER) not in speakers  # dev/test speaker
    assert "cv" + fa._short_hash("c" * 40) not in speakers  # a single clip: no reference possible
    assert not any(HELD_OUT_SENTENCE in r["text"] for r in cv)  # dev/test sentence
    counts = {s: sum(r["speaker"] == s for r in cv) for s in speakers}
    assert max(counts.values()) <= 6  # per-speaker cap
    assert all(r["seconds"] < 5.4 for r in cv)  # untrimmed: >= 5.5 s; the 2 s of silence around each clip is trimmed

    refs = fa.load_refs(cache / "fa") + fa.load_refs(cache / "ckb")
    assert len({r["speaker"] for r in refs if r["dataset"] == "cv_fa"}) <= 2  # refs for a few CV speakers only
    card = tmp_path / "hub" / "dataset" / "me/fa-codes" / "README.md"
    card.write_text("old card", "utf-8")
    hub_fa.ensure_data_card(update=True)
    assert "Common Voice" in card.read_text("utf-8")
    public = api.list_repo_files("me/fa-codes", repo_type="dataset")
    assert not any("ckb" in f for f in public)  # Kurdish data never reaches the public repo
    assert "ckb_tts4all" not in (tmp_path / "hub" / "dataset" / "me/fa-codes" / "refs.json").read_text("utf-8")

    # Persian only, tagged.
    m1 = tmp_path / "fa_run" / "manifests"
    train1, eval1 = fa.build_manifests(base, audio8_repo, work, cache / "fa", plan_fa, max_length=600, eval_size=4,
                                       default_voice="auto", lang_tag=True, manifest_dir=m1)
    train1, eval1 = m1 / "train.jsonl", m1 / "eval.jsonl"  # the work-dir copies are overwritten below
    # Persian + Kurdish in one model, tagged, Kurdish repeated twice.
    m2 = tmp_path / "joint_run" / "manifests"
    train2, eval2 = fa.build_manifests(base, audio8_repo, work, cache / "ckb", {**plan_fa, **plan_ckb}, max_length=600,
                                       eval_size=4, default_voice="auto", lang_tag=True,
                                       repeat={"ckb_tts4all": 2}, manifest_dir=m2)

    source = {r["target_codes"]: r for r in _rows(work, "")}
    for item in _items(train1, eval1, train2, eval2):
        row = source[item["target_codes"]]
        assert item["text"] == f"[{fa.dataset_lang(row['dataset'])}] {row['text']}"
        if row["dataset"] == "cv_fa":  # Common Voice speakers always come with a same-speaker reference
            assert source[item["reference_codes"]]["speaker"] == row["speaker"]
        if "reference_codes" in item:
            assert item["reference_text"] == source[item["reference_codes"]]["text"]  # the reference has no tag

    voices = json.loads((m2 / "voices.json").read_text("utf-8"))
    assert voices["default_by_lang"] == {"ckb": "ckb_tts4all:fatih", "fa": "mana"}
    for item in _items(train2):
        if "reference_codes" not in item:
            row = source[item["target_codes"]]
            assert fa._voice_of(row) in voices["defaults"]

    # Same evaluation rows for Persian in both runs; never Common Voice; both languages in the joint run.
    fa_eval1 = {i["id"] for i in _items(eval1)}
    eval2_items = _items(eval2)
    assert fa_eval1 and fa_eval1 == {i["id"] for i in eval2_items if i["text"].startswith("[fa] ")}
    assert any(i["text"].startswith("[ckb] ") for i in eval2_items)
    assert not any(source[i["target_codes"]]["dataset"] == "cv_fa" for i in eval2_items)
    assert {i["id"]: i for i in _items(eval1)} == {i["id"]: i for i in eval2_items if i["id"] in fa_eval1}

    ckb_train = [i for i in _items(train2) if i["text"].startswith("[ckb] ")]
    assert len(ckb_train) > 1.6 * len({i["id"] for i in ckb_train})  # oversampled about twice

    clone = fa.pick_clone_reference(refs, m2, lang="ckb")
    assert clone and clone["dataset"] == "ckb_tts4all" and clone["speaker"] != "fatih"

    model, processor = fa.load_for_inference(base, None)
    records = fa.write_samples(model, processor, tmp_path / "samples", [("fa", "سلام دنیا"), ("ckb", "سڵاو")],
                               clone, 40, "test", lang_tag=True)
    assert [r["lang"] for r in records] == ["fa", "ckb", "ckb"]  # the clone reads the Kurdish sentence


def test_start_from_another_run(fake_env, tmp_path):
    base, work, cache = fake_env
    api = FakeHfApi(tmp_path / "hub")
    hub = fa.HubStore("me/fa-codes", "me/fa-training", api=api)
    assert hub.download_checkpoint_weights("fa_tag", tmp_path / "init") is None

    state = fa.load_model(base).state_dict()
    ckpt = tmp_path / "ckpt" / "checkpoint-40"
    ckpt.mkdir(parents=True)
    save_file({k: v + 1 if v.is_floating_point() else v for k, v in state.items()}, str(ckpt / "model.safetensors"))
    (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": 40, "max_steps": 40}))
    (ckpt / "optimizer.pt").write_bytes(b"x" * 1000)
    hub.push_checkpoint("fa_tag", ckpt)

    got = hub.download_checkpoint_weights("fa_tag", tmp_path / "init")
    assert got.name == "checkpoint-40" and not (got / "optimizer.pt").exists()
    assert fa.training_progress(got) == (40, 40)
    out = fa.export_model(base, got, tmp_path / "init_model", info={"languages": ["fa"], "lang_tag": True})
    assert fa.read_model_info(out) == {"languages": ["fa"], "lang_tag": True}
    assert fa.read_model_info(base) == {}
    from safetensors.torch import load_file

    exported = load_file(str(out / "model.safetensors"))  # (load_model is faked to always read the base)
    key = next(k for k, v in state.items() if v.is_floating_point())
    assert torch.allclose(exported[key].float(), state[key].float() + 1, atol=1e-2)
