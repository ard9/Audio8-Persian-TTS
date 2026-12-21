import importlib.util
import json

import pytest

from conftest import ROOT

spec = importlib.util.spec_from_file_location("build_notebook", ROOT / "scripts" / "build_notebook.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def _code(key):
    return ["".join(c["source"]) for c in builder.build(key)["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("key", sorted(builder.NOTEBOOKS))
def test_committed_notebook_matches_builder(key):
    committed = (ROOT / "notebooks" / builder.NOTEBOOKS[key]).read_text(encoding="utf-8")
    assert committed == builder.render(key), "notebook is stale: run `python scripts/build_notebook.py`"
    notebook = json.loads(committed)
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    parts = [s for s in sources if s.startswith(("%%writefile fa_tools.py", "%%writefile -a fa_tools.py"))]
    assert parts[0].startswith("%%writefile fa_tools.py\n"), "the first part must create the file"
    assert all(p.startswith("%%writefile -a fa_tools.py\n") for p in parts[1:]), "later parts must append"
    embedded = "".join(p.split("\n", 1)[1] for p in parts)
    assert embedded == (ROOT / "src" / "fa_tools.py").read_text(encoding="utf-8")
    compile(embedded, "fa_tools", "exec")
    settings = sources[0]
    assert f'LANG = "{builder.SPECS[key]["lang"]}"' in settings


def test_kurdish_notebook_keeps_data_private():
    sources = "".join("".join(c["source"]) for c in builder.build("ckb")["cells"])
    assert "data_private=True" in sources and "DATA_CARD_CKB" in sources
    assert "cc-by-nc-4.0" in sources


@pytest.mark.parametrize("key", sorted(builder.V3_RUNS))
def test_v3_notebooks_follow_the_design(key):
    run = builder.V3_RUNS[key]
    code = _code(key)
    settings, everything = code[0], "\n".join(code)
    assert f'RUN_NAME = "{run["run"]}"' in settings
    assert f"LANG_TAG = {run['tag']}" in settings
    assert "EPOCHS = 3 " in settings and "LEARNING_RATE = 3e-5 " in settings  # identical in all six runs
    assert "USE_COMMON_VOICE = True" in settings
    assert "lang_tag=LANG_TAG" in everything
    assert "private=True, exist_ok=True" in everything  # exported models go to private repos first
    if "ckb" in run["langs"]:
        assert "data_private=True" in everything and 'MODEL_LICENSE = "cc-by-nc-4.0"' in settings
        assert "audio8-ckb-training" in settings
    if run["init"]:
        source = builder.V3_RUNS[run["init"]]
        assert f'INIT_FROM_RUN = "{source["run"]}"' in settings
        assert f"INIT_LANG_TAG = {source['tag']}" in settings
        assert "download_checkpoint_weights" in everything and "ALLOW_UNFINISHED_INIT" in everything
    if len(run["langs"]) > 1:  # each language keeps its own data folder and data repo
        assert 'DATA_DIR / "fa", PLAN_FA, OPTIONS, hub=HUB_FA' in everything
        assert 'DATA_DIR / "ckb", PLAN_CKB, OPTIONS, hub=HUB' in everything
