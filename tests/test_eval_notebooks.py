"""The evaluation notebooks: committed files match their builders, every code cell compiles, and the
synthesis cell of the current evaluation notebook works end to end with the fake model and Hub."""

import importlib.util
import json
import re

import numpy as np
import pytest
import soundfile as sf
from safetensors.torch import save_file

import fa_tools as fa
from conftest import ROOT
from fake_hub import FakeHfApi

BUILDERS = ["build_testset_notebook", "build_evaluate_v02_notebook", "build_evaluate_notebook"]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", BUILDERS)
def test_committed_eval_notebook_matches_builder(name):
    builder = _load(name)
    path = ROOT / "notebooks" / builder.NOTEBOOK
    assert path.read_text(encoding="utf-8") == builder.render(), f"stale: run `python scripts/eval/{name}.py`"
    for i, cell in enumerate(json.loads(builder.render())["cells"]):
        if cell["cell_type"] == "code":
            source = "\n".join(re.sub(r"^(\s*)[!%].*$", r"\1pass", line) for line in "".join(cell["source"]).split("\n"))
            compile(source, f"{name}[{i}]", "exec")


class _TestsetApi:
    """Stands in for the test-set dataset repo: nothing remote yet, uploads are recorded."""

    def __init__(self):
        self.uploads = []

    def list_repo_files(self, repo, repo_type=None):
        return []

    def upload_folder(self, folder_path, path_in_repo, **kwargs):
        self.uploads.append(path_in_repo)


def test_evaluate_notebook_gets_models_and_synthesizes(fake_env, tmp_path, monkeypatch):
    base, work, cache = fake_env
    builder = _load("build_evaluate_notebook")
    codes = ["".join(c["source"]) for c in json.loads(builder.render())["cells"] if c["cell_type"] == "code"]
    synth = codes[2].replace('Path("/content/models")', f'Path("{tmp_path / "models"}")')

    hub_api = FakeHfApi(tmp_path / "hub")
    real_store = fa.HubStore
    monkeypatch.setattr(fa, "HubStore", lambda data, train, **kw: real_store(data, train, api=hub_api, **kw))
    state = fa.load_model(base).state_dict()
    for run, step, total in (("fa_v3_tag", 40, 40), ("ckb_v3_base", 10, 40)):  # finished / not finished
        ckpt = tmp_path / "ckpts" / run / f"checkpoint-{step}"
        ckpt.mkdir(parents=True)
        save_file({k: v.contiguous() for k, v in state.items()}, str(ckpt / "model.safetensors"))
        (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": total}))
        train_repo = "me/audio8-fa-training" if run.startswith("fa") else "me/audio8-ckb-training"
        real_store("me/data", train_repo, api=hub_api).push_checkpoint(run, ckpt)

    ts = tmp_path / "testset"
    items = {}
    for lang in ("fa", "ckb"):
        (ts / lang).mkdir(parents=True)
        items[lang] = []
        for k in range(2):
            ref = f"{lang}/ref{k}.wav"
            sf.write(ts / ref, (np.random.default_rng(k).standard_normal(24000) * 0.1).astype(np.float32), 24000)
            items[lang].append({"id": f"{lang}_spk0{k}_1", "speaker": f"s{k}", "gender": "female",
                                "target_text": "سلام" if lang == "fa" else "سڵاو", "ref_text": "سلام دنیا",
                                "ref_audio": ref, "target_audio": ref})
    testset_api = _TestsetApi()
    systems = {
        "v3_4_fa_tag": dict(langs=["fa"], source="run", run="fa_v3_tag", train_repo="me/audio8-fa-training",
                            data_repo="me/fa-codes", lang_tag=True),
        "v3_2_ckb_base": dict(langs=["ckb"], source="run", run="ckb_v3_base", train_repo="me/audio8-ckb-training",
                              data_repo="me/ckb-codes", lang_tag=False),
        "v3_6_joint_tag": dict(langs=["fa", "ckb"], source="run", run="joint_v3_tag", train_repo="me/audio8-ckb-training",
                               data_repo="me/ckb-codes", lang_tag=True),
        "audio8_untuned": dict(langs=["fa", "ckb"], source="base"),
    }
    calls = []
    real_synth = fa.synthesize
    monkeypatch.setattr(fa, "synthesize", lambda *a, **k: calls.append(k["lang_tag"]) or real_synth(*a, **k))
    g = {"TS": str(ts), "items": items, "SYSTEMS": systems, "RUN_SYSTEMS": list(systems), "ALLOW_UNFINISHED": False,
         "CKB_DATA": "me/ckb-codes", "MAX_FRAMES": 30, "TEMPERATURE": 0.8, "SEED": 1, "fa": fa, "api": testset_api,
         "json": json, "TESTSET_REPO": "me/testset", "snapshot_download": lambda repo, **kw: str(base)}
    (tmp_path / "models" / "audio8_base").mkdir(parents=True)
    (tmp_path / "models" / "audio8_base" / "codec.pth").write_bytes(b"x")
    monkeypatch.setattr(fa, "export_model", lambda b, ckpt, out, info=None: (out.mkdir(parents=True, exist_ok=True),
                        (out / "model.safetensors").write_bytes(b"w"),
                        (out / fa.MODEL_INFO_FILE).write_text(json.dumps(info)))[0])
    exec(synth, g)

    assert g["FOLDERS"] == {"v3_4_fa_tag": "v3_4_fa_tag", "audio8_untuned": "audio8_untuned"}  # unfinished/missing runs skipped
    record = json.loads((ts / "outputs" / "v3_4_fa_tag" / "model.json").read_text())
    assert record["run"] == "fa_v3_tag" and record["checkpoint"] == "checkpoint-40" and record["lang_tag"] is True
    assert sorted(p.name for p in (ts / "outputs" / "audio8_untuned").glob("*.wav")) == sorted(
        f"{it['id']}.wav" for lang in items for it in items[lang])
    assert calls == [True, True, False, False, False, False]  # the tag only for the tagged model
    assert "outputs/v3_4_fa_tag" in testset_api.uploads

    # A second run with a different checkpoint in the same folder is refused instead of mixing outputs.
    (ts / "outputs" / "v3_4_fa_tag" / "model.json").write_text(json.dumps({**record, "checkpoint": "checkpoint-20"}))
    with pytest.raises(SystemExit):
        exec(synth, g)
