"""Persian (Farsi) fine-tuning helpers for Audio8 TTS (Colab, Kaggle or any GPU machine).

Everything that needs to survive the end of a session lives on the Hugging Face
Hub: prepared codec data (one .tar per dataset part, in a dataset repo) and the
train/eval manifests, checkpoints and audio samples (in a private model repo).
Local disk is only a cache, so re-running the notebook on any machine resumes
instead of starting over.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

CODEC_SAMPLE_RATE = 44100
FRAMES_PER_SECOND = CODEC_SAMPLE_RATE / 2048  # ~21.5 codec frames per second
CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")

DATASETS: dict[str, dict[str, Any]] = {
    "mana": {
        "repo": "MahtaFetrat/Mana-TTS",
        "files": [f"dataset/dataset_part_{i:03d}.parquet" for i in range(1, 78)],
    },
    "gptinformal": {
        "repo": "MahtaFetrat/GPTInformal-Persian",
        "files": [f"dataset/dataset_part_{i}.parquet" for i in range(1, 6)],
    },
    # Central Kurdish (Sorani): 35 h, 3 speakers, 24 kHz WAV + metadata.csv, CC BY-NC-ND 4.0.
    # It has no parquet parts, so its rows are split into 12 fixed parts (every 12th row),
    # each holding all three speakers. Prepared data from it must stay in a private repo.
    "ckb_tts4all": {
        "repo": "aranemini/central-kurdish-tts4all",
        "format": "csv_wav",
        "lang": "ckb",
        "metadata": "metadata.csv",
        "files": [f"part_{i:02d}" for i in range(1, 13)],
    },
    # Common Voice 17.0 (CC0): many speakers recorded with ordinary microphones. Used to
    # teach voice cloning: every Common Voice speaker is trained with a reference clip of the
    # same speaker, never as the default voice. Only the "train" split is used; speakers and
    # sentences of the dev/test splits (where the unseen-speaker test set comes from) are
    # excluded explicitly as well. Speaker IDs are replaced by short hashes. Each audio tar of
    # the mirror is split into `subparts` parts (every clip goes to one part by a hash of its
    # file name), so one part takes minutes to encode and a disconnect loses little work.
    "cv_fa": {
        "repo": "fsicoli/common_voice_17_0",
        "format": "cv_tar",
        "lang": "fa",
        "cv_lang": "fa",
        "split": "train",
        "subparts": 8,
        "min_up_votes": 2,
        "max_down_votes": 0,
        "max_per_speaker": 200,  # a few heavy contributors must not dominate
        "ref_speakers": 3,  # reference clips stored (for the voice-clone test) for at most 3 speakers
        "trim_silence": True,
    },
    "cv_ckb": {
        "repo": "fsicoli/common_voice_17_0",
        "format": "cv_tar",
        "lang": "ckb",
        "cv_lang": "ckb",
        "split": "train",
        "subparts": 8,
        "min_up_votes": 2,
        "max_down_votes": 0,
        "max_per_speaker": 200,
        "ref_speakers": 3,
        "trim_silence": True,
    },
}


def dataset_lang(name: str) -> str:
    return DATASETS[name].get("lang", "fa")


def _list_source_files(repo: str) -> list[str]:
    from huggingface_hub import HfApi

    return list(HfApi(token=hf_token()).list_repo_files(repo, repo_type="dataset"))


def _natural_key(text: str) -> list[Any]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def dataset_files(name: str) -> list[str]:
    """The parts of a dataset, in a fixed order. Common Voice parts are listed from the mirror once."""
    spec = DATASETS[name]
    if "files" not in spec:
        if spec.get("format") != "cv_tar":
            raise ValueError(f"{name}: no file list")
        prefix = f"audio/{spec['cv_lang']}/{spec['split']}/"
        tars = sorted((f for f in _list_source_files(spec["repo"]) if f.startswith(prefix) and f.endswith(".tar")),
                      key=_natural_key)
        if not tars:
            raise RuntimeError(f"{name}: no audio tars under {prefix} in {spec['repo']}")
        spec["files"] = [f"{tar}|{k}" for tar in tars for k in range(int(spec.get("subparts", 1)))]
    return spec["files"]


def log(message: str) -> None:
    print(f"[fa] {message}", flush=True)


# ---------------------------------------------------------------------------
# Text normalization: Persian and Central Kurdish (same at training and test time)
# ---------------------------------------------------------------------------

_CHAR_MAP = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ه",
        "أ": "ا",
        "إ": "ا",
        "ٱ": "ا",
        "«": '"',
        "»": '"',
        "٬": ",",
        "٫": ".",
        "–": "-",
        "—": "-",
    }
)
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_DIACRITICS_RE = re.compile("[ً-ٰٟۖ-ۭ]")
# The repo's clean_text() drops Unicode "C*" characters, which includes ZWNJ
# (U+200C). We remove it explicitly so training and inference always agree.
_INVISIBLE_RE = re.compile("[​-‏‪-‮⁦-⁩﻿]")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _int_to_words(value: str) -> str:
    try:
        from num2fawords import words
    except ImportError:  # keep digits if the package is missing
        return value
    text = words(int(value))
    if text.startswith("یک هزار"):
        text = text[len("یک ") :]
    return text


def _number_to_words(match: re.Match[str]) -> str:
    token = match.group()
    if "," in token:
        whole, _, rest = token.partition(",")
        if len(rest) == 3:  # thousands separator: 1,234
            return _int_to_words(whole + rest)
        return f"{_int_to_words(whole)} ، {_int_to_words(rest)}"
    if "." in token:
        whole, _, frac = token.partition(".")
        return f"{_int_to_words(whole)} ممیز {_int_to_words(frac)}"
    return _int_to_words(token)


def normalize_fa(text: Any) -> str:
    """Light, deterministic Persian normalization for TTS input."""
    text = unicodedata.normalize("NFC", str(text or ""))
    text = text.translate(_CHAR_MAP).translate(_DIGITS)
    text = _DIACRITICS_RE.sub("", text)
    text = _INVISIBLE_RE.sub("", text)
    text = text.replace("ـ", "")  # tatweel
    text = re.sub(r"(?<=\d)[,٬](?=\d{3}\b)", "", text)
    text = text.replace("%", " درصد ").replace("٪", " درصد ")
    text = _NUMBER_RE.sub(lambda m: f" {_number_to_words(m)} ", text)
    text = re.sub(r"\s+([،,.!?؟:;؛])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# Central Kurdish (Sorani). Sorani has its own letters (ە ڕ ڵ ۆ ێ ڤ), so the
# Persian rules above must not be applied to it.
_CKB_CHAR_MAP = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ە",
        "ھ": "ه",  # heh doachashmee -> heh, as in the KLPT normalizer
        "«": '"',
        "»": '"',
        "٬": ",",
        "٫": ".",
        "–": "-",
        "—": "-",
    }
)
_CKB_ONES = ["سفر", "یەک", "دوو", "سێ", "چوار", "پێنج", "شەش", "حەوت", "هەشت", "نۆ",
             "دە", "یازدە", "دوازدە", "سێزدە", "چواردە", "پازدە", "شازدە", "حەڤدە", "هەژدە", "نۆزدە"]
_CKB_TENS = ["", "", "بیست", "سی", "چل", "پەنجا", "شەست", "حەفتا", "هەشتا", "نەوەد"]
_CKB_SCALES = [(10**9, "ملیار"), (10**6, "ملیۆن"), (1000, "هەزار")]


def _ckb_below_1000(n: int) -> str:
    parts = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        parts.append("سەد" if hundreds == 1 else f"{_CKB_ONES[hundreds]} سەد")
    if rest >= 20:
        tens, ones = divmod(rest, 10)
        parts.append(_CKB_TENS[tens] if not ones else f"{_CKB_TENS[tens]} و {_CKB_ONES[ones]}")
    elif rest:
        parts.append(_CKB_ONES[rest])
    return " و ".join(parts)


def ckb_number_words(value: int) -> str:
    """Sorani number words, e.g. 1402 -> هەزار و چوار سەد و دوو."""
    if value == 0:
        return _CKB_ONES[0]
    parts = []
    for scale, name in _CKB_SCALES:
        count, value = divmod(value, scale)
        if count:
            parts.append(name if count == 1 and scale == 1000 else f"{ckb_number_words(count)} {name}")
    if value:
        parts.append(_ckb_below_1000(value))
    return " و ".join(parts)


def _ckb_int(value: str) -> str:
    return ckb_number_words(int(value)) if len(value) <= 12 else " ".join(_CKB_ONES[int(d)] for d in value)


def _ckb_number(match: re.Match[str]) -> str:
    token = match.group()
    if "," in token:
        whole, _, rest = token.partition(",")
        if len(rest) == 3:
            return _ckb_int(whole + rest)
        return f"{_ckb_int(whole)} ، {_ckb_int(rest)}"
    if "." in token:
        whole, _, frac = token.partition(".")
        return f"{_ckb_int(whole)} پۆینت {_ckb_int(frac)}"
    return _ckb_int(token)


def normalize_ckb(text: Any) -> str:
    """Light, deterministic Central Kurdish (Sorani) normalization for TTS input."""
    text = unicodedata.normalize("NFC", str(text or ""))
    text = text.translate(_CKB_CHAR_MAP).translate(_DIGITS)
    text = text.replace("ه\u200c", "ە")  # old typing convention: heh + ZWNJ for the vowel ە
    text = _DIACRITICS_RE.sub("", text)
    text = _INVISIBLE_RE.sub("", text)
    text = text.replace("ـ", "")  # tatweel
    text = re.sub(r"(?<=\d)[,٬](?=\d{3}\b)", "", text)
    text = re.sub(r"(\d+(?:[.,]\d+)?)\s*[%٪]", r" لەسەدا \1 ", text)
    text = _NUMBER_RE.sub(lambda m: f" {_ckb_number(m)} ", text)
    text = re.sub(r"\s+([،,.!?؟:;؛])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


NORMALIZERS: dict[str, Callable[[Any], str]] = {"fa": normalize_fa, "ckb": normalize_ckb}


def normalize_text(text: Any, lang: str = "fa") -> str:
    """Normalize with the rules of `lang` ("fa" = Persian, "ckb" = Central Kurdish)."""
    if lang not in NORMALIZERS:
        raise ValueError(f"unknown language {lang!r}; expected one of {sorted(NORMALIZERS)}")
    return NORMALIZERS[lang](text)


def split_sentences(text: str, max_chars: int = 150, lang: str = "fa") -> list[str]:
    """Split long input into chunks the model handles well (README: <=150 chars)."""
    text = normalize_text(text, lang)
    if len(text) <= max_chars:
        return [text] if text else []
    pieces = re.split(r"(?<=[.!?؟؛])\s+", text)
    chunks: list[str] = []
    for piece in pieces:
        while len(piece) > max_chars:
            cut = max(piece.rfind("،", 0, max_chars), piece.rfind(",", 0, max_chars))
            if cut < max_chars // 3:
                cut = piece.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            chunks.append(piece[: cut + 1].strip())
            piece = piece[cut + 1 :].strip()
        if piece:
            if chunks and len(chunks[-1]) + len(piece) + 1 <= max_chars:
                chunks[-1] = f"{chunks[-1]} {piece}"
            else:
                chunks.append(piece)
    return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def gpu_profile() -> dict[str, Any]:
    """Pick precision and batch settings from the attached GPU."""
    import torch

    if not torch.cuda.is_available():
        return {"name": "CPU", "memory_gb": 0, "precision": "fp32", "batch_size": 1, "grad_accum": 16}
    props = torch.cuda.get_device_properties(0)
    memory_gb = props.total_memory / 1024**3
    native_bf16 = props.major >= 8  # T4/V100 only emulate bf16
    if memory_gb >= 38:
        batch_size, grad_accum = 8, 2
    elif memory_gb >= 22:
        batch_size, grad_accum = 4, 4
    else:
        batch_size, grad_accum = 2, 8
    return {
        "name": props.name,
        "memory_gb": round(memory_gb, 1),
        "precision": "bf16" if native_bf16 else "fp16",
        "batch_size": batch_size,
        "grad_accum": grad_accum,
    }


def inference_dtype():
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
        return torch.bfloat16
    return torch.float32


def device_name() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def add_repo_to_path(repo_dir: str | Path) -> None:
    repo_dir = str(Path(repo_dir).resolve())
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)


def load_model(base_dir: str | Path, dtype=None):
    """Load the Audio8 model (remote code) from the downloaded base checkpoint."""
    import torch
    from transformers import AutoModel

    return AutoModel.from_pretrained(
        str(base_dir), trust_remote_code=True, dtype=dtype or torch.float32
    )


def load_processor(base_dir: str | Path):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(str(base_dir), trust_remote_code=True)


def load_config(base_dir: str | Path):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(str(base_dir), trust_remote_code=True)


def hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:  # Colab secrets panel (key icon) -> HF_TOKEN
        from google.colab import userdata  # type: ignore

        token = userdata.get("HF_TOKEN")
        if token:
            return token
    except Exception:
        pass
    try:  # Kaggle: Add-ons -> Secrets -> HF_TOKEN
        from kaggle_secrets import UserSecretsClient  # type: ignore

        token = UserSecretsClient().get_secret("HF_TOKEN")
        if token:
            return token
    except Exception:
        pass
    try:  # a token saved by huggingface_hub.login()
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Hugging Face Hub storage (data + checkpoints), so any machine can resume
# ---------------------------------------------------------------------------

DATA_CARD = """---
license: cc0-1.0
language:
  - fa
task_categories:
  - text-to-speech
tags:
  - persian
  - farsi
  - audio8
  - codec-codes
pretty_name: Mana-TTS + GPTInformal + Common Voice as Audio8 codec codes
---

# Persian speech as Audio8 codec codes

Pre-encoded training data for [Audio8-Persian-TTS](https://github.com/ard9/Audio8-Persian-TTS):
each `shards/*.tar` holds one part of a source dataset, converted to Audio8 TTS codec indices
(`[10, T]` int16 arrays, ~21.5 frames per second) plus a JSONL manifest with the normalized text.
Using these files skips downloading and encoding the raw audio.

Sources (all CC0-1.0):
- [Mana-TTS](https://huggingface.co/datasets/MahtaFetrat/Mana-TTS) — Qharabagh et al., NAACL 2025
- [GPTInformal-Persian](https://huggingface.co/datasets/MahtaFetrat/GPTInformal-Persian)
- Common Voice 17.0, Persian, `train` split only (`shards/cv_fa__*`) — Ardila et al., LREC 2020,
  via the [fsicoli/common_voice_17_0](https://huggingface.co/datasets/fsicoli/common_voice_17_0) mirror.
  Speaker IDs are replaced by short hashes; at most 200 clips per speaker; leading and trailing
  silence is trimmed.

The codes can be decoded back to audio with the Audio8 codec, so the original speakers' voices are
contained here. As requested by the dataset authors, do not use this data to imitate the speakers'
voices for malicious purposes.
"""

DATA_CARD_CKB = """---
license: cc-by-nc-nd-4.0
language:
  - ckb
task_categories:
  - text-to-speech
tags:
  - kurdish
  - sorani
  - central-kurdish
  - audio8
  - codec-codes
pretty_name: central-kurdish-tts4all as Audio8 codec codes (private)
---

# Central Kurdish speech as Audio8 codec codes (private)

Pre-encoded training data for the Central Kurdish (Sorani) notebook of
[Audio8-Persian-TTS](https://github.com/ard9/Audio8-Persian-TTS), made from
[aranemini/central-kurdish-tts4all](https://huggingface.co/datasets/aranemini/central-kurdish-tts4all)
and (in `shards/cv_ckb__*`) the `train` split of Common Voice 17.0 Central Kurdish (CC0-1.0, speaker
IDs replaced by short hashes).

**Keep this repository private.** The source is licensed CC BY-NC-ND 4.0, which does not allow
sharing modified versions; these codec codes can be decoded back to the original voices.
"""


class HubStore:
    """Keeps prepared data (dataset repo) and training checkpoints (model repo) on the Hub.

    * data repo (public by default; private for data whose license forbids sharing it):
      ``shards/<shard>.tar``, ``refs.json``, ``refs/*.wav``
    * training repo (private): ``runs/<run>/checkpoints/checkpoint-N``, ``runs/<run>/samples``,
      ``runs/<run>/manifests``. Only the newest checkpoint is kept and the git history is squashed
      so old weights do not keep using storage.
    """

    def __init__(self, data_repo: str, train_repo: str, token: str | None = None,
                 data_private: bool = False, api: Any = None, data_card: str = DATA_CARD):
        if api is None:
            from huggingface_hub import HfApi

            token = token or hf_token()
            if not token:
                raise RuntimeError("HF_TOKEN not found: add a Hugging Face write token to the Secrets panel")
            api = HfApi(token=token)
        self.api = api
        self.data_repo = data_repo
        self.train_repo = train_repo
        self.data_card = data_card
        self.api.create_repo(data_repo, repo_type="dataset", private=data_private, exist_ok=True)
        if data_private and hasattr(self.api, "update_repo_settings"):  # an existing repo keeps its visibility
            self.api.update_repo_settings(data_repo, repo_type="dataset", private=True)
        self.api.create_repo(train_repo, repo_type="model", private=True, exist_ok=True)
        self._data_files: set[str] | None = None

    # -- helpers
    def _retry(self, what: str, fn: Callable[[], Any], attempts: int = 3) -> Any:
        for attempt in range(1, attempts + 1):
            try:
                return fn()
            except Exception as exc:
                if attempt == attempts:
                    raise
                log(f"{what} failed ({type(exc).__name__}: {exc}); retrying in {10 * attempt}s")
                time.sleep(10 * attempt)

    def data_files(self, refresh: bool = False) -> set[str]:
        if self._data_files is None or refresh:
            self._data_files = set(self.api.list_repo_files(self.data_repo, repo_type="dataset"))
        return self._data_files

    def train_files(self) -> list[str]:
        return list(self.api.list_repo_files(self.train_repo, repo_type="model"))

    # -- data
    def has_data(self, path: str) -> bool:
        return path in self.data_files()

    def download_data(self, path: str, data_dir: Path) -> Path:
        local = self._retry(f"download {path}", lambda: self.api.hf_hub_download(
            repo_id=self.data_repo, filename=path, repo_type="dataset", local_dir=str(data_dir)))
        return Path(local)

    def upload_data(self, local: Path, path: str, message: str | None = None) -> None:
        self._retry(f"upload {path}", lambda: self.api.upload_file(
            path_or_fileobj=str(local), path_in_repo=path, repo_id=self.data_repo,
            repo_type="dataset", commit_message=message or f"Add {path}"))
        self.data_files().add(path)

    def ensure_data_card(self, update: bool = False) -> None:
        """Upload the dataset card if the repo has none; with ``update``, also replace an older text."""
        if update and "README.md" in self.data_files():
            with tempfile.TemporaryDirectory() as tmp:
                current = self.download_data("README.md", Path(tmp)).read_text("utf-8")
            if current != self.data_card:
                self.api.upload_file(path_or_fileobj=self.data_card.encode("utf-8"), path_in_repo="README.md",
                                     repo_id=self.data_repo, repo_type="dataset", commit_message="Update dataset card")
            return
        if "README.md" not in self.data_files():
            self.api.upload_file(path_or_fileobj=self.data_card.encode("utf-8"), path_in_repo="README.md",
                                 repo_id=self.data_repo, repo_type="dataset", commit_message="Add dataset card")
            self.data_files().add("README.md")

    def pull_refs(self, data_dir: Path) -> None:
        for path in sorted(self.data_files()):
            if (path == "refs.json" or path.startswith("refs/")) and not (data_dir / path).is_file():
                self.download_data(path, data_dir)

    def push_refs(self, data_dir: Path, refs: list[dict[str, Any]]) -> None:
        for ref in refs:
            rel = f"refs/{Path(ref['audio']).name}"
            if not self.has_data(rel) and (data_dir / rel).is_file():
                self.upload_data(data_dir / rel, rel)
        if (data_dir / "refs.json").is_file():
            self.upload_data(data_dir / "refs.json", "refs.json", "Update refs.json")

    # -- runs (private training repo)
    def push_run_files(self, run: str, local_dir: Path, subdir: str) -> None:
        if not local_dir.is_dir():
            return
        self._retry(f"upload {subdir}", lambda: self.api.upload_folder(
            folder_path=str(local_dir), path_in_repo=f"runs/{run}/{subdir}", repo_id=self.train_repo,
            repo_type="model", commit_message=f"{run}: update {subdir}"))

    def pull_run_files(self, run: str, subdir: str, local_dir: Path) -> bool:
        prefix = f"runs/{run}/{subdir}/"
        wanted = [f for f in self.train_files() if f.startswith(prefix)]
        if not wanted:
            return False
        staging = local_dir.parent / f".hub_{local_dir.name}"
        self._retry(f"download {subdir}", lambda: self.api.snapshot_download(
            repo_id=self.train_repo, repo_type="model", allow_patterns=[prefix + "*"], local_dir=str(staging)))
        source = staging / "runs" / run / subdir
        local_dir.mkdir(parents=True, exist_ok=True)
        for item in source.rglob("*"):
            if item.is_file():
                target = local_dir / item.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(item), target)
        shutil.rmtree(staging, ignore_errors=True)
        return True

    def remote_checkpoints(self, run: str) -> list[int]:
        pattern = re.compile(rf"^runs/{re.escape(run)}/checkpoints/checkpoint-(\d+)/trainer_state\.json$")
        return sorted(int(m.group(1)) for f in self.train_files() if (m := pattern.match(f)))

    def push_checkpoint(self, run: str, checkpoint: Path) -> None:
        log(f"uploading {checkpoint.name} to {self.train_repo} ...")
        started = time.time()
        self._retry(f"upload {checkpoint.name}", lambda: self.api.upload_folder(
            folder_path=str(checkpoint), path_in_repo=f"runs/{run}/checkpoints/{checkpoint.name}",
            repo_id=self.train_repo, repo_type="model", commit_message=f"{run}: {checkpoint.name}"))
        log(f"uploaded {checkpoint.name} in {(time.time() - started) / 60:.1f} min")

    def prune_checkpoints(self, run: str, keep: int = 1) -> list[int]:
        steps = self.remote_checkpoints(run)
        removed = steps[: max(0, len(steps) - max(1, keep))]
        for step in removed:
            self.api.delete_folder(path_in_repo=f"runs/{run}/checkpoints/checkpoint-{step}",
                                   repo_id=self.train_repo, repo_type="model",
                                   commit_message=f"{run}: remove checkpoint-{step}")
        if removed:  # without squashing, deleted weights stay in git history and keep using storage
            try:
                self.api.super_squash_history(repo_id=self.train_repo, repo_type="model")
            except Exception as exc:
                log(f"could not squash history ({type(exc).__name__}: {exc})")
        return removed

    def download_checkpoint_weights(self, run: str, local_dir: Path) -> Path | None:
        """Only the weights and trainer state of a run's newest checkpoint (no optimizer state):
        enough to start another run from it."""
        steps = self.remote_checkpoints(run)
        if not steps:
            return None
        name = f"checkpoint-{steps[-1]}"
        target = Path(local_dir) / name
        staging = Path(local_dir) / ".hub_weights"
        for rel in ("model.safetensors", "trainer_state.json"):
            if not (target / rel).is_file():
                path = f"runs/{run}/checkpoints/{name}/{rel}"
                log(f"downloading {path} from {self.train_repo} ...")
                local = self._retry(f"download {rel}", lambda path=path: self.api.hf_hub_download(
                    repo_id=self.train_repo, filename=path, repo_type="model", local_dir=str(staging)))
                target.mkdir(parents=True, exist_ok=True)
                shutil.move(str(local), target / rel)
        shutil.rmtree(staging, ignore_errors=True)
        return target

    def download_latest_checkpoint(self, run: str, output_dir: Path) -> Path | None:
        steps = self.remote_checkpoints(run)
        if not steps:
            return None
        name = f"checkpoint-{steps[-1]}"
        log(f"downloading {name} from {self.train_repo} ...")
        self.pull_run_files(run, f"checkpoints/{name}", Path(output_dir) / name)
        return Path(output_dir) / name


def pick_clone_reference(refs: list[dict[str, Any]], manifest_dir: str | Path,
                         lang: str | None = None) -> dict[str, Any] | None:
    """A reference clip of a speaker other than the default voice(s) (for the voice-clone test),
    optionally of one language."""
    voices_file = Path(manifest_dir) / "voices.json"
    default = json.loads(voices_file.read_text("utf-8"))["default"] if voices_file.is_file() else None
    defaults = set(default) if isinstance(default, list) else {default}
    for ref in refs:
        if lang is not None and DATASETS.get(ref["dataset"], {}).get("lang", "fa") != lang:
            continue
        voice = f"{ref['dataset']}:{ref['speaker']}" if ref.get("speaker") else ref["dataset"]
        if voice not in defaults:
            return ref
    return None


def load_refs(data_dir: str | Path) -> list[dict[str, Any]]:
    """refs.json with audio paths resolved for this machine (older files stored absolute paths)."""
    data_dir = Path(data_dir)
    path = data_dir / "refs.json"
    refs = json.loads(path.read_text("utf-8")) if path.is_file() else []
    for ref in refs:
        audio = Path(ref["audio"])
        if not (audio.is_absolute() and audio.is_file()):
            ref["audio"] = str(data_dir / "refs" / audio.name)
    return refs


# ---------------------------------------------------------------------------
# Reading the source datasets (parquet parts, or WAV files + metadata.csv)
# ---------------------------------------------------------------------------


def _norm_col(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def iter_parquet_rows(path: Path, batch_rows: int = 32) -> Iterator[dict[str, Any]]:
    """Yield rows with keys: file_name, transcript, duration, match_quality, audio, samplerate."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    columns = {_norm_col(field.name): field.name for field in pf.schema_arrow}
    aliases = {
        "file_name": ("file_name", "filename", "id", "path"),
        "transcript": ("transcript", "text", "sentence", "normalized_text"),
        "duration": ("duration",),
        "match_quality": ("match_quality",),
        "audio": ("audio",),
        "samplerate": ("samplerate", "sample_rate", "sampling_rate", "sr"),
    }
    picked: dict[str, str] = {}
    for key, options in aliases.items():
        for option in options:
            if option in columns:
                picked[key] = columns[option]
                break
    for required in ("transcript", "audio"):
        if required not in picked:
            raise ValueError(f"{path.name}: missing column {required!r}; found {list(columns)}")

    for batch in pf.iter_batches(batch_size=batch_rows, columns=list(picked.values())):
        cols = {key: batch.column(batch.schema.get_field_index(name)) for key, name in picked.items()}
        audio_col = cols["audio"]
        audio_type = audio_col.type
        is_list = pa.types.is_list(audio_type) or pa.types.is_large_list(audio_type)
        if is_list:
            offsets = audio_col.offsets.to_numpy()
            values = audio_col.values.to_numpy(zero_copy_only=False)
        for i in range(batch.num_rows):
            row: dict[str, Any] = {}
            for key, col in cols.items():
                if key != "audio":
                    row[key] = col[i].as_py()
            if not audio_col[i].is_valid:
                continue
            if is_list:
                row["audio"] = np.array(values[offsets[i] : offsets[i + 1]], dtype=np.float32)
            else:
                row["audio"], row["samplerate"] = _decode_audio_cell(audio_col[i].as_py())
            yield row


def _csv_part_rows(metadata: Path, part: str, parts: int) -> list[dict[str, str]]:
    """Rows of one fixed part: sorted by file name, then every `parts`-th row."""
    import csv

    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        rows = [{_norm_col(k): (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(handle)]
    if rows and not {"file_name", "text"} <= set(rows[0]):
        raise ValueError(f"{metadata.name}: expected columns file_name,text[,speaker]; found {list(rows[0])}")
    rows.sort(key=lambda r: r["file_name"])
    index = int(re.sub(r"\D", "", part)) - 1
    return rows[index::parts]


def iter_csv_wav_rows(rows: list[dict[str, str]], audio_dir: Path) -> Iterator[dict[str, Any]]:
    """Yield rows with keys: file_name, transcript, speaker, audio, samplerate."""
    import soundfile as sf

    for row in rows:
        path = audio_dir / row["file_name"]
        if not path.is_file():
            continue
        audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
        yield {
            "file_name": Path(row["file_name"]).name,
            "transcript": row["text"],
            "speaker": row.get("speaker") or path.parent.name,
            "audio": audio.mean(axis=1),
            "samplerate": int(rate),
        }


def _short_hash(text: str, length: int = 10) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]


def _read_cv_tsv(path: Path) -> list[dict[str, str]]:
    import csv

    csv.field_size_limit(10**7)
    with path.open(encoding="utf-8", newline="") as handle:
        return [{k: (v or "") for k, v in row.items() if k}
                for row in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)]


_CV_SELECTIONS: dict[str, dict[str, tuple[str, str]]] = {}


def cv_selection(dataset: str, download_dir: Path) -> dict[str, tuple[str, str]]:
    """Common Voice clips to use: file name -> (sentence, anonymous speaker id).

    Keeps clips with enough up votes and no down votes, drops any speaker or sentence that also
    occurs in the dev or test split, keeps at most ``max_per_speaker`` clips per speaker (picked
    by a hash of the file name, so the choice never changes) and drops speakers with a single
    clip (a reference clip must come from another recording of the same speaker).
    """
    if dataset in _CV_SELECTIONS:
        return _CV_SELECTIONS[dataset]
    spec = DATASETS[dataset]
    lang, split = spec["cv_lang"], spec["split"]
    held_out_speakers: set[str] = set()
    held_out_sentences: set[str] = set()
    for other in ("dev", "test"):
        if other == split:
            continue
        for row in _read_cv_tsv(_download(spec["repo"], f"transcript/{lang}/{other}.tsv", download_dir)):
            held_out_speakers.add(row.get("client_id", ""))
            held_out_sentences.add(normalize_text(row.get("sentence", ""), spec.get("lang", "fa")))
    rows = _read_cv_tsv(_download(spec["repo"], f"transcript/{lang}/{split}.tsv", download_dir))
    by_speaker: dict[str, list[dict[str, str]]] = {}
    dropped = {"votes": 0, "held_out_speaker": 0, "held_out_sentence": 0}
    for row in rows:
        try:
            up, down = int(row.get("up_votes") or 0), int(row.get("down_votes") or 0)
        except ValueError:
            up, down = 0, 1
        if up < int(spec.get("min_up_votes", 2)) or down > int(spec.get("max_down_votes", 0)):
            dropped["votes"] += 1
        elif row.get("client_id", "") in held_out_speakers:
            dropped["held_out_speaker"] += 1
        elif normalize_text(row.get("sentence", ""), spec.get("lang", "fa")) in held_out_sentences:
            dropped["held_out_sentence"] += 1
        else:
            by_speaker.setdefault(row["client_id"], []).append(row)
    selected: dict[str, tuple[str, str]] = {}
    cap = int(spec.get("max_per_speaker", 10**9))
    for client_id, items in by_speaker.items():
        items = sorted(items, key=lambda r: _short_hash(r["path"], 16))[:cap]
        if len(items) < 2:
            continue
        speaker = "cv" + _short_hash(client_id)
        for row in items:
            selected[Path(row["path"]).name] = (row["sentence"], speaker)
    speakers = len({s for _, s in selected.values()})
    log(f"{dataset}: {len(selected)} of {len(rows)} clips from {speakers} speakers selected; dropped {dropped}")
    _CV_SELECTIONS[dataset] = selected
    return selected


def cv_part_of(name: str, parts: int) -> int:
    return int(_short_hash(name, 8), 16) % max(1, parts)


def iter_cv_tar_rows(tar_path: Path, selected: dict[str, tuple[str, str]], part: int, parts: int
                     ) -> Iterator[dict[str, Any]]:
    """Yield the selected clips of one sub-part of a Common Voice audio tar."""
    with tarfile.open(tar_path, "r") as handle:
        for member in handle:
            name = Path(member.name).name
            if not member.isfile() or name not in selected or cv_part_of(name, parts) != part:
                continue
            data = handle.extractfile(member).read()
            try:
                audio, rate = _decode_audio_bytes(data)
            except Exception as exc:
                log(f"could not decode {name}: {type(exc).__name__}: {exc}")
                continue
            sentence, speaker = selected[name]
            yield {"file_name": name, "transcript": sentence, "speaker": speaker, "audio": audio, "samplerate": rate}


def _decode_audio_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """WAV/FLAC/OGG/MP3 bytes -> mono float32. MP3 needs libsndfile >= 1.1; otherwise ffmpeg is used."""
    import io
    import subprocess

    import soundfile as sf

    try:
        array, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return array.mean(axis=1), int(rate)
    except Exception:
        result = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(CODEC_SAMPLE_RATE), "pipe:1"],
            input=data, capture_output=True, check=True)
        return np.frombuffer(result.stdout, dtype=np.float32).copy(), CODEC_SAMPLE_RATE


def trim_silence(audio: np.ndarray, rate: int, threshold_db: float = -40.0, pad_seconds: float = 0.15) -> np.ndarray:
    """Cut leading/trailing silence (Common Voice clips often start and end with a second of it)."""
    frame = max(1, int(rate * 0.02))
    count = audio.size // frame
    if count < 3:
        return audio
    rms = np.sqrt(np.mean(audio[: count * frame].reshape(count, frame) ** 2, axis=1) + 1e-12)
    loud = np.nonzero(rms > max(float(rms.max()) * 10 ** (threshold_db / 20), 1e-4))[0]
    if loud.size == 0:
        return audio
    pad = int(pad_seconds * rate)
    return audio[max(0, loud[0] * frame - pad) : min(audio.size, (loud[-1] + 1) * frame + pad)]


def _decode_audio_cell(cell: Any) -> tuple[np.ndarray, int]:
    import io

    import soundfile as sf

    data = cell.get("bytes") if isinstance(cell, dict) else cell
    if not data:
        raise ValueError("audio cell has no bytes")
    array, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return array.mean(axis=1), int(rate)


def _to_codec_rate(audio: np.ndarray, rate: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if int(rate) != CODEC_SAMPLE_RATE:
        import torch
        from torchaudio.functional import resample

        audio = resample(torch.from_numpy(audio), int(rate), CODEC_SAMPLE_RATE).numpy()
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.999:
        audio = audio * (0.95 / peak)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _safe_id(*parts: str) -> str:
    raw = "_".join(str(p) for p in parts if p)
    raw = re.sub(r"\.(wav|mp3|flac)$", "", raw, flags=re.IGNORECASE)
    return re.sub(r"[^\w.-]+", "_", raw).strip("._") or "item"


# ---------------------------------------------------------------------------
# Codec encoding (data preparation)
# ---------------------------------------------------------------------------


class CodecEncoder:
    """Turns 44.1 kHz waveforms into [10, T] codec indices, like audio8_tts_prepare.py."""

    def __init__(self, base_dir: str | Path, device: str | None = None):
        import torch

        self.device = torch.device(device or device_name())
        self.dtype = inference_dtype() if self.device.type == "cuda" else torch.float32
        self.model = load_model(base_dir, dtype=self.dtype).eval()
        self.model.load_codec(device=self.device, dtype=self.dtype)
        self.num_codebooks = int(self.model.config.num_codebooks)

    def _encode(self, waveforms: list[np.ndarray]) -> list[np.ndarray]:
        import torch

        lengths = torch.tensor([w.size for w in waveforms], dtype=torch.long)
        values = torch.zeros((len(waveforms), 1, int(lengths.max())), dtype=torch.float32)
        for index, wave in enumerate(waveforms):
            values[index, 0, : wave.size] = torch.from_numpy(wave)
        with torch.inference_mode():
            codes, code_lengths = self.model.encode_audio(
                values.to(self.device), lengths.to(self.device)
            )
        result = []
        for index in range(len(waveforms)):
            length = int(code_lengths[index])
            array = codes[index, :, :length].cpu().numpy()
            if array.shape[0] != self.num_codebooks or array.shape[1] == 0:
                raise RuntimeError(f"codec returned shape {array.shape}")
            result.append(array.astype(np.int16))
        return result

    def encode(self, waveforms: list[np.ndarray]) -> list[np.ndarray | None]:
        import torch

        try:
            return list(self._encode(waveforms))
        except Exception as exc:  # fall back to one clip at a time
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            if len(waveforms) == 1:
                log(f"encode failed: {type(exc).__name__}: {exc}")
                return [None]
            out: list[np.ndarray | None] = []
            for wave in waveforms:
                try:
                    out.extend(self._encode([wave]))
                except Exception as single_exc:
                    log(f"encode failed: {type(single_exc).__name__}: {single_exc}")
                    out.append(None)
            return out

    def close(self) -> None:
        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@dataclass
class PrepOptions:
    min_seconds: float = 1.0
    max_seconds: float = 20.0
    only_high_quality: bool = True
    batch_seconds: float = 160.0
    refs_per_dataset: int = 2


def _shard_name(dataset: str, filename: str) -> str:
    if "|" in filename:  # a sub-part of a Common Voice tar: "audio/fa/train/fa_train_0.tar|3"
        tar, index = filename.rsplit("|", 1)
        return f"{dataset}__{Path(tar).stem}_p{int(index):02d}"
    return f"{dataset}__{Path(filename).stem}"


_DOWNLOAD_SLOTS = threading.Semaphore(4)  # at most 4 downloads at the same time (avoids HTTP 429)


def _download(repo: str, filename: str, target_dir: Path) -> Path:
    """Download one file of a source dataset, with retries. A file already on disk is reused
    without asking Hugging Face at all (thousands of WAV files would hit the rate limit)."""
    from huggingface_hub import hf_hub_download

    target = Path(target_dir) / filename
    if target.is_file() and target.stat().st_size > 0:
        return target
    Path(target_dir).mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 11):
        try:
            with _DOWNLOAD_SLOTS:
                return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset",
                                            local_dir=str(target_dir), token=hf_token()))
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in (401, 403, 404) or attempt == 10:
                raise
            wait = min(300, 30 * attempt) if status == 429 else 10 * attempt
            log(f"download problem ({status or type(exc).__name__}) on {filename}; waiting {wait}s, try {attempt}/10")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _atomic_copy(local: Path, final: Path) -> None:
    final.parent.mkdir(parents=True, exist_ok=True)
    partial_path = final.with_name(final.name + ".partial")
    shutil.copyfile(local, partial_path)
    os.replace(partial_path, final)


def _extract_shard(tar_path: Path, work_dir: Path) -> None:
    with tarfile.open(tar_path, "r") as handle:
        members = handle.getmembers()
        for member in members:
            target = (work_dir / member.name).resolve()
            if not str(target).startswith(str(work_dir.resolve())) or member.issym() or member.islnk():
                raise RuntimeError(f"unsafe path in {tar_path.name}: {member.name}")
        try:
            handle.extractall(work_dir, members=members, filter="data")
        except TypeError:  # Python without tarfile extraction filters
            handle.extractall(work_dir, members=members)


def prepare_shard(
    encoder: Callable[[], CodecEncoder],
    dataset: str,
    filename: str,
    work_dir: Path,
    data_dir: Path,
    options: PrepOptions,
    refs: list[dict[str, Any]],
    hub: HubStore | None = None,
) -> dict[str, float]:
    """Download one dataset part, encode it, and store a tar in data_dir (and on the Hub)."""
    import soundfile as sf

    shard = _shard_name(dataset, filename)
    tar_cached = data_dir / "shards" / f"{shard}.tar"
    local_manifest = work_dir / "shards" / f"{shard}.jsonl"
    if local_manifest.is_file():
        return {"status": "local"}
    hub_path = f"shards/{shard}.tar"
    if tar_cached.is_file():
        _extract_shard(tar_cached, work_dir)
        if hub is not None and not hub.has_data(hub_path):  # cached locally but missing on the Hub
            hub.upload_data(tar_cached, hub_path)
            return {"status": "restored, uploaded to Hub"}
        return {"status": "restored"}
    if hub is not None and hub.has_data(hub_path):
        _extract_shard(hub.download_data(hub_path, data_dir), work_dir)
        return {"status": "downloaded from Hub"}

    started = time.time()
    spec = DATASETS[dataset]
    lang = spec.get("lang", "fa")
    if spec.get("format") == "csv_wav":
        source_dir = work_dir / "downloads" / dataset
        metadata = _download(spec["repo"], spec["metadata"], source_dir)
        part_rows = _csv_part_rows(metadata, filename, len(spec["files"]))
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda r: _download(spec["repo"], r["file_name"], source_dir), part_rows))
        source_rows = iter_csv_wav_rows(part_rows, source_dir)

        def cleanup() -> None:
            for r in part_rows:
                (source_dir / r["file_name"]).unlink(missing_ok=True)
    elif spec.get("format") == "cv_tar":
        source_dir = work_dir / "downloads" / dataset
        selected = cv_selection(dataset, source_dir)
        tar_name, part_index = filename.rsplit("|", 1)
        parts = int(spec.get("subparts", 1))
        cv_tar = _download(spec["repo"], tar_name, source_dir)
        source_rows = iter_cv_tar_rows(cv_tar, selected, int(part_index), parts)

        def cleanup() -> None:  # the tar is shared by its sub-parts: delete it after the last one
            if int(part_index) == parts - 1:
                cv_tar.unlink(missing_ok=True)
    else:
        parquet = _download(spec["repo"], filename, work_dir / "downloads")
        source_rows = iter_parquet_rows(parquet)

        def cleanup() -> None:
            parquet.unlink(missing_ok=True)
    codes_rel = Path("codes") / shard
    (work_dir / codes_rel).mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    skipped = {"quality": 0, "length": 0, "text": 0, "encode": 0}
    pending: list[tuple[str, str, str | None, np.ndarray]] = []
    stem_tag = re.sub(r"\D", "", Path(filename).stem) or Path(filename).stem
    seen_ids: set[str] = set()

    def ref_count(speaker: str | None) -> int:
        return sum(1 for r in refs if r["dataset"] == dataset and r.get("speaker") == speaker)

    def ref_allowed(speaker: str | None) -> bool:
        limit = spec.get("ref_speakers")  # datasets with many speakers keep refs for a few only
        if limit is None:
            return True
        with_refs = {r.get("speaker") for r in refs if r["dataset"] == dataset}
        return speaker in with_refs or len(with_refs) < int(limit)

    def flush() -> None:
        if not pending:
            return
        pending.sort(key=lambda item: item[3].size)
        batches: list[list[tuple[str, str, str | None, np.ndarray]]] = [[]]
        total = 0
        for item in pending:
            if batches[-1] and total + item[3].size > options.batch_seconds * CODEC_SAMPLE_RATE:
                batches.append([])
                total = 0
            batches[-1].append(item)
            total += item[3].size
        for batch in batches:
            encoded = encoder().encode([wave for _, _, _, wave in batch])
            for (sample_id, text, speaker, wave), codes in zip(batch, encoded):
                if codes is None:
                    skipped["encode"] += 1
                    continue
                rel = codes_rel / f"{sample_id}.npy"
                np.save(work_dir / rel, codes)
                seconds = wave.size / CODEC_SAMPLE_RATE
                row = {
                    "id": sample_id,
                    "dataset": dataset,
                    "text": text,
                    "target_codes": rel.as_posix(),
                    "frames": int(codes.shape[1]),
                    "seconds": round(seconds, 3),
                }
                if speaker:  # multi-speaker datasets; references are paired per speaker
                    row["speaker"] = speaker
                rows.append(row)
                if ref_count(speaker) < options.refs_per_dataset and 4.0 <= seconds <= 9.0 and ref_allowed(speaker):
                    ref_dir = data_dir / "refs"
                    ref_dir.mkdir(parents=True, exist_ok=True)
                    ref_path = ref_dir / f"{sample_id}.wav"
                    sf.write(ref_path, wave, CODEC_SAMPLE_RATE)
                    ref = {"dataset": dataset, "id": sample_id, "text": text, "audio": f"refs/{ref_path.name}"}
                    if speaker:
                        ref["speaker"] = speaker
                    refs.append(ref)
        pending.clear()

    for row in source_rows:
        quality = str(row.get("match_quality") or "").upper()
        if options.only_high_quality and quality and quality != "HIGH":
            skipped["quality"] += 1
            continue
        text = normalize_text(row.get("transcript"), lang)
        if len(text) < 2:
            skipped["text"] += 1
            continue
        rate = int(float(row.get("samplerate") or CODEC_SAMPLE_RATE))
        if spec.get("trim_silence"):
            row["audio"] = trim_silence(row["audio"], rate)
        seconds = row["audio"].size / max(rate, 1)
        if not options.min_seconds <= seconds <= options.max_seconds:
            skipped["length"] += 1
            continue
        sample_id = _safe_id(dataset, stem_tag, str(row.get("file_name") or len(seen_ids)))
        if sample_id in seen_ids:
            sample_id = f"{sample_id}_{len(seen_ids)}"
        seen_ids.add(sample_id)
        pending.append((sample_id, text, row.get("speaker"), _to_codec_rate(row["audio"], rate)))
        if len(pending) >= 96:
            flush()
    flush()

    local_manifest.parent.mkdir(parents=True, exist_ok=True)
    with local_manifest.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    local_tar = work_dir / "tmp" / f"{shard}.tar"
    local_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(local_tar, "w") as handle:
        handle.add(work_dir / codes_rel, arcname=codes_rel.as_posix())
        handle.add(local_manifest, arcname=f"shards/{shard}.jsonl")
    _atomic_copy(local_tar, tar_cached)
    local_tar.unlink(missing_ok=True)
    if hub is not None:
        hub.upload_data(tar_cached, hub_path)
    cleanup()
    hours = sum(r["seconds"] for r in rows) / 3600
    return {
        "status": "prepared",
        "clips": len(rows),
        "hours": round(hours, 2),
        "minutes_taken": round((time.time() - started) / 60, 1),
        **{f"skipped_{k}": v for k, v in skipped.items()},
    }


def prepare_all(
    base_dir: str | Path,
    work_dir: str | Path,
    data_dir: str | Path,
    plan: dict[str, int],
    options: PrepOptions | None = None,
    hub: HubStore | None = None,
) -> None:
    """plan maps dataset name -> number of dataset parts to use (from the start).

    data_dir is a local cache with one .tar per prepared part.
    With a HubStore, parts already on the Hub are downloaded instead of re-encoded, and newly
    prepared parts are uploaded.
    """
    options = options or PrepOptions()
    work_dir, data_dir = Path(work_dir), Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if hub is not None:
        hub.ensure_data_card()
        hub.pull_refs(data_dir)
    refs_path = data_dir / "refs.json"
    refs: list[dict[str, Any]] = json.loads(refs_path.read_text("utf-8")) if refs_path.is_file() else []
    holder: dict[str, CodecEncoder] = {}

    def get_encoder() -> CodecEncoder:
        if "encoder" not in holder:
            log("loading codec for encoding ...")
            holder["encoder"] = CodecEncoder(base_dir)
        return holder["encoder"]

    jobs = [(name, f) for name, count in plan.items() for f in dataset_files(name)[: max(0, count)]]
    try:
        for index, (dataset, filename) in enumerate(jobs, 1):
            result = prepare_shard(get_encoder, dataset, filename, work_dir, data_dir, options, refs, hub)
            log(f"[{index}/{len(jobs)}] {_shard_name(dataset, filename)}: {result}")
            if result.get("status") == "prepared":
                refs_path.write_text(json.dumps(refs, ensure_ascii=False, indent=1), "utf-8")
                if hub is not None:
                    hub.push_refs(data_dir, refs)
    finally:
        if "encoder" in holder:
            holder["encoder"].close()
    total = 0.0
    for manifest in sorted((work_dir / "shards").glob("*.jsonl")):
        with manifest.open(encoding="utf-8") as handle:
            total += sum(json.loads(line)["seconds"] for line in handle if line.strip())
    if hub is not None and refs and not hub.has_data("refs.json"):
        refs_path.write_text(json.dumps(refs, ensure_ascii=False, indent=1), "utf-8")
        hub.push_refs(data_dir, refs)
    log(f"data ready: {total / 3600:.1f} hours of audio")


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------


def _voice_of(row: dict[str, Any]) -> str:
    return f"{row['dataset']}:{row['speaker']}" if row.get("speaker") else row["dataset"]


def lang_tag_text(text: str, lang: str) -> str:
    """The language tag put in front of the text when a model is trained with tags: "[fa] ..."."""
    return f"[{lang}] {text}"


def build_manifests(
    base_dir: str | Path,
    repo_dir: str | Path,
    work_dir: str | Path,
    data_dir: str | Path,
    plan: dict[str, int],
    max_length: int = 1024,
    eval_size: int = 200,
    reference_prob: float = 0.3,
    always_reference: tuple[str, ...] = ("gptinformal",),
    default_voice: str | None = None,
    seed: int = 1234,
    rebuild: bool = False,
    manifest_dir: str | Path | None = None,
    hub: HubStore | None = None,
    run: str | None = None,
    lang_tag: bool = False,
    repeat: dict[str, float] | None = None,
) -> tuple[Path, Path]:
    """Build train/eval JSONL files in the repo's prepared format.

    References are always from the same speaker: rows are grouped into voices by their
    ``speaker`` field (multi-speaker datasets) or by dataset. ``default_voice`` names the voices
    trained without a reference (comma-separated, one per language); ``"auto"`` picks, for each
    language, the voice with the most audio (Common Voice speakers are never picked). Every
    other voice always gets a reference, so the voice used when no reference is given stays a
    single speaker per language, while the model also learns voice cloning. Without
    ``default_voice`` the datasets in ``always_reference`` always get a reference and the rest
    get one with probability ``reference_prob``.

    ``lang_tag`` puts "[fa] " / "[ckb] " in front of every text. ``repeat`` maps a dataset to a
    repeat factor (e.g. ``{"ckb_tts4all": 2}``) to oversample it; each copy gets its own
    reference clip. Evaluation rows are picked per language from the non-Common-Voice datasets
    by a hash of their id, so runs that share those datasets share the same evaluation set.
    The manifests are stored on the Hub and reused, keeping the sample order identical across
    sessions.
    """
    import torch

    add_repo_to_path(repo_dir)
    from audio8_tts_data import build_sft_example, load_codes

    work_dir, data_dir = Path(work_dir), Path(data_dir)
    manifests_dir = Path(manifest_dir) if manifest_dir else data_dir / "manifests"
    train_path, eval_path = work_dir / "train.jsonl", work_dir / "eval.jsonl"
    repeat = {k: float(v) for k, v in (repeat or {}).items() if float(v) != 1.0}
    key: dict[str, Any] = {"plan": plan, "max_length": max_length, "ref": reference_prob, "format": 3}
    if default_voice is not None:
        key["default_voice"] = default_voice
    if lang_tag:
        key["lang_tag"] = True
    if repeat:
        key["repeat"] = repeat
    plan_key = json.dumps(key, sort_keys=True)
    plan_file = manifests_dir / "plan.json"
    if hub is not None and run and not rebuild and not plan_file.is_file():
        hub.pull_run_files(run, "manifests", manifests_dir)
    if (
        not rebuild
        and plan_file.is_file()
        and plan_file.read_text("utf-8") == plan_key
        and (manifests_dir / "train.jsonl").is_file()
    ):
        shutil.copyfile(manifests_dir / "train.jsonl", train_path)
        shutil.copyfile(manifests_dir / "eval.jsonl", eval_path)
        log("reused saved manifests (same data plan)")
        return train_path, eval_path
    if plan_file.is_file() and plan_file.read_text("utf-8") != plan_key and run:
        log(f"note: the saved manifests of {run} were made with other settings; building new ones")

    wanted = {_shard_name(n, f) for n, c in plan.items() for f in dataset_files(n)[:c]}
    rows: list[dict[str, Any]] = []
    for manifest in sorted((work_dir / "shards").glob("*.jsonl")):
        if manifest.stem not in wanted:
            continue
        with manifest.open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    if not rows:
        raise RuntimeError("no prepared data found; run the data preparation cell first")
    missing = sorted(wanted - {m.stem for m in (work_dir / "shards").glob("*.jsonl")})
    if missing:
        log(f"warning: {len(missing)} planned parts are not prepared, e.g. {missing[:3]}")

    tokenizer = load_processor(base_dir).tokenizer
    config = load_config(base_dir)
    by_voice: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_voice.setdefault(_voice_of(row), []).append(row)
    voice_lang = {v: dataset_lang(items[0]["dataset"]) for v, items in by_voice.items()}
    is_cv = {v: DATASETS[items[0]["dataset"]].get("format") == "cv_tar" for v, items in by_voice.items()}
    candidates = {
        name: [r for r in items if 3 * FRAMES_PER_SECOND <= r["frames"] <= 9 * FRAMES_PER_SECOND]
        for name, items in by_voice.items()
    }

    defaults: list[str] = []
    if default_voice is not None:
        names = [s.strip() for s in str(default_voice).split(",") if s.strip()] or ["auto"]
        for name in names:
            if name != "auto":
                if name not in by_voice:
                    shown = sorted(v for v in by_voice if not is_cv[v])
                    raise ValueError(f"default_voice {name!r} not found; voices: {shown}")
                defaults.append(name)
        if "auto" in names:
            for lang in sorted(set(voice_lang.values())):
                if any(voice_lang[d] == lang for d in defaults):
                    continue
                pool = [v for v in by_voice if voice_lang[v] == lang and not is_cv[v]]
                if pool:
                    defaults.append(max(pool, key=lambda v: sum(r["seconds"] for r in by_voice[v])))
        cv_voices = sum(is_cv.values())
        shown = sorted(v for v in by_voice if not is_cv[v])
        log(f"voices: {shown}" + (f" + {cv_voices} Common Voice speakers" if cv_voices else "")
            + f"; default (no reference): {defaults}")

    # Evaluation rows: per language, from the non-Common-Voice datasets, by a hash of the id.
    eval_ids: set[str] = set()
    for lang in sorted(set(voice_lang.values())):
        pool = sorted((r["id"] for v, items in by_voice.items() if voice_lang[v] == lang and not is_cv[v]
                       for r in items), key=lambda i: _short_hash(f"{seed}:{i}", 16))
        if pool:
            eval_ids.update(pool[: min(eval_size, max(1, len(pool) // 20))])

    def fits(text: str, row: dict[str, Any], ref: dict[str, Any] | None) -> bool:
        try:
            build_sft_example(
                tokenizer=tokenizer,
                config=config,
                text=text,
                target_codes=load_codes(work_dir / row["target_codes"]),
                reference_codes=load_codes(work_dir / ref["target_codes"]) if ref else None,
                reference_text=ref["text"] if ref else None,
                max_length=max_length,
            )
            return True
        except ValueError:
            return False

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    dropped = 0
    no_reference = 0
    for name in sorted(by_voice):
        if defaults:
            prob = reference_prob if name in defaults else 1.0
        else:
            prob = 1.0 if name in always_reference else reference_prob
        pool = candidates.get(name) or []
        lang = voice_lang[name]
        for row in by_voice[name]:
            in_eval = row["id"] in eval_ids
            factor = 1.0 if in_eval else repeat.get(row["dataset"], 1.0)
            # Each row draws from its own seeded generator: the same row gets the same reference
            # in every run, whatever other data the run has.
            rng = random.Random(f"{seed}:{row['id']}")
            copies = int(factor) + (1 if rng.random() < factor - int(factor) else 0)
            text = lang_tag_text(row["text"], lang) if lang_tag else row["text"]
            for _copy in range(copies):
                ref = None
                if pool and rng.random() < prob:
                    for _ in range(5):
                        pick = rng.choice(pool)
                        if pick["id"] != row["id"]:
                            ref = pick
                            break
                if ref is not None and not fits(text, row, ref):
                    ref = None
                if ref is None and defaults and name not in defaults:
                    no_reference += 1  # would leak this speaker into the default (no-reference) voice
                    continue
                if ref is None and not fits(text, row, None):
                    dropped += 1
                    continue
                item = {"id": row["id"], "text": text, "target_codes": row["target_codes"]}
                if ref is not None:
                    item.update(reference_codes=ref["target_codes"], reference_text=ref["text"])
                (eval_rows if in_eval else train_rows).append(item)

    random.Random(seed).shuffle(train_rows)
    eval_rows.sort(key=lambda r: _short_hash(f"{seed}:{r['id']}", 16))
    for path, items in ((train_path, train_rows), (eval_path, eval_rows)):
        with path.open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    manifests_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(train_path, manifests_dir / "train.jsonl")
    shutil.copyfile(eval_path, manifests_dir / "eval.jsonl")
    plan_file.write_text(plan_key, "utf-8")
    if defaults:
        (manifests_dir / "voices.json").write_text(json.dumps(
            {"default": defaults[0] if len(defaults) == 1 else defaults, "defaults": defaults,
             "default_by_lang": {voice_lang[d]: d for d in defaults}, "lang_tag": bool(lang_tag),
             "voices": sorted(by_voice)}, ensure_ascii=False), "utf-8")
    if hub is not None and run:
        hub.push_run_files(run, manifests_dir, "manifests")
    final_rows = train_rows + eval_rows
    with_ref = sum(1 for r in final_rows if "reference_codes" in r)
    hours: dict[str, float] = {}
    for row in rows:
        hours[row["dataset"]] = hours.get(row["dataset"], 0.0) + row["seconds"] / 3600
    log(
        f"manifests: train={len(train_rows)} eval={len(eval_rows)} "
        f"with_reference={with_ref} dropped_too_long={dropped}"
        + (f" dropped_no_reference={no_reference}" if no_reference else "")
        + " | hours: " + ", ".join(f"{k}={v:.1f}" for k, v in sorted(hours.items()))
    )
    del tokenizer
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return train_path, eval_path


# ---------------------------------------------------------------------------
# Speech generation (used by the training callback and the test cells)
# ---------------------------------------------------------------------------


def _generation_layers(core) -> list[Any]:
    layers = list(getattr(core, "layers", [])) + list(getattr(core, "fast_layers", []))
    return [getattr(layer, "attention", None) for layer in layers if getattr(layer, "attention", None) is not None]


def _snapshot_caches(core) -> list[tuple[Any, bool, Any]]:
    snapshot = []
    for attention in _generation_layers(core):
        existed = "kv_cache" in attention.__dict__ or "kv_cache" in attention._modules or "kv_cache" in attention._buffers
        snapshot.append((attention, existed, getattr(attention, "kv_cache", None)))
    return snapshot


def _restore_caches(snapshot: list[tuple[Any, bool, Any]]) -> None:
    """generate() leaves static KV caches on every layer; put things back as they were."""
    for attention, existed, value in snapshot:
        if existed:
            setattr(attention, "kv_cache", value)
        else:
            for store in (attention._modules, attention._buffers, attention.__dict__):
                store.pop("kv_cache", None)


def synthesize(
    model,
    processor,
    text: str,
    reference_audio: str | None = None,
    reference_text: str | None = None,
    max_frames: int = 600,
    temperature: float = 0.8,
    top_p: float = 0.95,
    top_k: int = 50,
    seed: int | None = 1234,
    lang: str = "fa",
    lang_tag: bool = False,
) -> tuple[np.ndarray, int, bool]:
    """Generate one waveform. Long text is split into chunks and joined.

    ``lang_tag`` must match training: a model trained with language tags gets "[fa] " /
    "[ckb] " in front of every chunk (not in front of the reference transcript).
    """
    import torch

    chunks = split_sentences(text, lang=lang)
    if lang_tag:
        chunks = [lang_tag_text(chunk, lang) for chunk in chunks]
    if not chunks:
        raise ValueError("text is empty after normalization")
    device = next(model.parameters()).device
    sample_rate = int(model.config.codec_sample_rate)
    pieces: list[np.ndarray] = []
    all_finished = True
    snapshot = _snapshot_caches(model)
    try:
        for index, chunk in enumerate(chunks):
            kwargs: dict[str, Any] = {"text": [chunk], "return_tensors": "pt"}
            if reference_audio:
                kwargs.update(
                    reference_audio=[str(reference_audio)],
                    reference_text=[normalize_text(reference_text or "", lang)],
                )
            inputs = processor(**kwargs)
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
            generator = None
            if seed is not None:
                generator = torch.Generator(device=device).manual_seed(int(seed) + index)
            output = model.generate(
                **inputs,
                max_new_tokens=int(max_frames),
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=True,
                return_dict_in_generate=True,
                generator=generator,
            )
            finished = getattr(output, "finished", None)
            if finished is not None:
                all_finished = all_finished and bool(finished[0])
            waveforms, lengths = model.decode_audio(output.codes)
            pieces.append(waveforms[0, : int(lengths[0])].float().cpu().numpy())
            if index < len(chunks) - 1:
                pieces.append(np.zeros(int(0.18 * sample_rate), dtype=np.float32))
    finally:
        _restore_caches(snapshot)
    return np.concatenate(pieces), sample_rate, all_finished


def _show_audio(path: Path, title: str) -> None:
    try:
        from IPython.display import Audio, Markdown, display

        display(Markdown(f"**{title}**"))
        display(Audio(str(path)))
    except Exception:
        log(f"saved {path}")


def write_samples(
    model,
    processor,
    out_dir: Path,
    sentences: list[Any],
    reference: dict[str, Any] | None,
    max_frames: int,
    title: str,
    lang: str = "fa",
    lang_tag: bool = False,
) -> list[dict[str, Any]]:
    """Each sentence is a text (in ``lang``) or a (lang, text) pair, for models with two languages.
    The voice-clone sample reads the first sentence in the reference clip's language, if one is given."""
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = [tuple(s) if isinstance(s, (list, tuple)) else (lang, s) for s in sentences]
    jobs = [(f"s{i + 1:02d}", text, None, text_lang) for i, (text_lang, text) in enumerate(pairs)]
    if reference and pairs:
        ref_lang = DATASETS.get(reference.get("dataset", ""), {}).get("lang")
        clone_lang, clone_text = next((p for p in pairs if p[0] == ref_lang), pairs[0])
        jobs.append(("clone", clone_text, reference, clone_lang))
    records = []
    for name, text, ref, text_lang in jobs:
        started = time.time()
        audio, rate, finished = synthesize(
            model,
            processor,
            text,
            reference_audio=ref["audio"] if ref else None,
            reference_text=ref["text"] if ref else None,
            max_frames=max_frames,
            lang=text_lang,
            lang_tag=lang_tag,
        )
        path = out_dir / f"{name}.wav"
        sf.write(path, audio, rate)
        note = "" if finished else " (did not reach the end of the sentence - normal early on)"
        label = "voice clone" if ref else f"sentence {name[1:]}"
        _show_audio(path, f"{title} | {label} | {len(audio) / rate:.1f}s{note}")
        records.append(
            {"file": path.name, "text": text, "lang": text_lang, "clone": bool(ref), "finished": finished,
             "seconds": round(len(audio) / rate, 2), "gen_seconds": round(time.time() - started, 1)}
        )
    return records


# ---------------------------------------------------------------------------
# Local checkpoints
# ---------------------------------------------------------------------------


def checkpoint_is_complete(path: Path) -> bool:
    try:
        state = path / "trainer_state.json"
        weights = path / "model.safetensors"
        if not (state.is_file() and weights.is_file() and weights.stat().st_size > 0):
            return False
        json.loads(state.read_text("utf-8"))
        if not any((path / name).is_file() for name in ("optimizer.pt", "optimizer.bin")):
            return False
        from safetensors import safe_open

        with safe_open(str(weights), framework="pt") as handle:
            return len(list(handle.keys())) > 0
    except Exception:
        return False


def list_checkpoints(output_dir: str | Path) -> list[tuple[int, Path]]:
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return []
    found = []
    for path in output_dir.iterdir():
        match = CHECKPOINT_RE.match(path.name)
        if match and path.is_dir():
            found.append((int(match.group(1)), path))
    return sorted(found)


def find_resume_checkpoint(output_dir: str | Path) -> Path | None:
    """Newest complete checkpoint. Incomplete ones (cut off by a disconnect) are set aside."""
    for step, path in reversed(list_checkpoints(output_dir)):
        if checkpoint_is_complete(path):
            return path
        broken = path.with_name(f"broken-{path.name}-{int(time.time())}")
        log(f"checkpoint {path.name} is incomplete (likely a disconnect); moving it aside")
        try:
            path.rename(broken)
            shutil.rmtree(broken, ignore_errors=True)
        except OSError as exc:
            log(f"could not move {path.name}: {exc}")
    return None


def rotate_checkpoints(output_dir: str | Path, keep: int) -> list[str]:
    """Delete older local checkpoints by step number."""
    complete = [(s, p) for s, p in list_checkpoints(output_dir) if checkpoint_is_complete(p)]
    removed = []
    for _step, path in complete[: max(0, len(complete) - max(1, keep))]:
        shutil.rmtree(path, ignore_errors=True)
        removed.append(path.name)
    return removed


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def enable_slow_checkpointing(core) -> None:
    """Activation checkpointing for the slow AR layers.

    ArkttsModel does not implement Transformers' gradient_checkpointing_enable(),
    so the repo's default GRADIENT_CHECKPOINTING=true would fail. We wrap each
    slow layer ourselves; the fast branch uses the repo's own switch.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    for layer in core.layers:
        if getattr(layer, "_fa_checkpointed", False):
            continue
        original = layer.forward

        def forward(*args, _original=original, **kwargs):
            if core.training and torch.is_grad_enabled():
                return checkpoint(_original, *args, use_reentrant=False, **kwargs)
            return _original(*args, **kwargs)

        layer.forward = forward
        layer._fa_checkpointed = True
    core.gradient_checkpointing = True  # read by the repo's fast_codebook_logits()


@dataclass
class TrainConfig:
    base_dir: str
    repo_dir: str
    train_jsonl: str
    eval_jsonl: str | None
    output_dir: str  # local checkpoint folder (a cache when the Hub is used)
    samples_dir: str  # local samples folder (mirrored to the Hub)
    precision: str = "auto"  # auto | bf16 | fp16 | fp32
    batch_size: int = 0  # 0 = auto
    grad_accum: int = 0  # 0 = auto
    learning_rate: float = 3e-5
    epochs: float = 3.0
    warmup_ratio: float = 0.03
    save_steps: int = 300
    keep_checkpoints: int = 2
    max_length: int = 1024
    freeze_fast_ar: bool = False
    freeze_slow_ar: bool = False
    optim: str = "adamw_8bit"
    test_sentences: tuple[str, ...] = ()
    lang: str = "fa"  # text normalization for the test sentences: "fa" or "ckb"
    lang_tag: bool = False  # the model is trained with "[fa] " / "[ckb] " in front of the text
    clone_reference: dict[str, Any] | None = None
    sample_max_frames: int = 500
    logging_steps: int = 20
    num_workers: int = 2
    seed: int = 1234
    hub: Any = None  # HubStore: back up every checkpoint and the samples to the Hub
    hub_run: str | None = None
    hub_keep: int = 1


def gpu_memory_stats(reset_peak: bool = False) -> dict[str, float]:
    """GPU memory in GB: in use now, peak since the last reset, and reserved by PyTorch (what nvidia-smi shows)."""
    import torch

    if not torch.cuda.is_available():
        return {}
    gb = 1024**3
    stats = {
        "gpu_mem_alloc_gb": round(torch.cuda.memory_allocated() / gb, 2),
        "gpu_mem_peak_gb": round(torch.cuda.max_memory_allocated() / gb, 2),
        "gpu_mem_reserved_gb": round(torch.cuda.memory_reserved() / gb, 2),
    }
    if reset_peak:
        torch.cuda.reset_peak_memory_stats()
    return stats


def _resolve_training_settings(cfg: TrainConfig) -> dict[str, Any]:
    profile = gpu_profile()
    precision = profile["precision"] if cfg.precision == "auto" else cfg.precision
    if precision == "bf16" and profile["name"] != "CPU":
        import torch

        if torch.cuda.get_device_properties(0).major < 8:
            log("this GPU has no native bf16; switching to fp16")
            precision = "fp16"
    if profile["name"] == "CPU":
        precision = "fp32"
    optim = cfg.optim
    if optim.endswith("8bit"):
        try:
            import bitsandbytes  # noqa: F401
            import torch

            if not torch.cuda.is_available():
                raise ImportError("8-bit Adam needs a GPU")
        except Exception as exc:
            log(f"8-bit Adam unavailable ({exc}); using adamw_torch")
            optim = "adamw_torch"
    return {
        "gpu": profile["name"],
        "precision": precision,
        "batch_size": cfg.batch_size or profile["batch_size"],
        "grad_accum": cfg.grad_accum or profile["grad_accum"],
        "optim": optim,
    }


def train(cfg: TrainConfig) -> Path | None:
    """Fine-tune with automatic resume, per-checkpoint audio samples and safe rotation."""
    import torch
    from transformers import TrainerCallback, TrainingArguments

    add_repo_to_path(cfg.repo_dir)
    import audio8_tts_sft as sft

    settings = _resolve_training_settings(cfg)
    log(
        f"GPU={settings['gpu']} precision={settings['precision']} batch={settings['batch_size']} "
        f"x accum={settings['grad_accum']} optim={settings['optim']}"
    )
    output_dir, samples_dir = Path(cfg.output_dir), Path(cfg.samples_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    processor = load_processor(cfg.base_dir)
    # fp32 master weights + autocast (bf16/fp16). The repo default trains pure
    # bf16 weights, where small learning-rate updates are often rounded away.
    model = load_model(cfg.base_dir, dtype=torch.float32)
    if cfg.max_length > int(model.config.max_seq_len):
        raise ValueError(f"max_length {cfg.max_length} > model limit {model.config.max_seq_len}")
    sft.set_trainable_modules(model, freeze_slow=cfg.freeze_slow_ar, freeze_fast=cfg.freeze_fast_ar)
    enable_slow_checkpointing(model)

    train_dataset = sft.Audio8TTSDataset(
        Path(cfg.train_jsonl), tokenizer=processor.tokenizer, config=model.config,
        max_length=cfg.max_length, max_samples=None,
    )
    eval_dataset = None
    if cfg.eval_jsonl and Path(cfg.eval_jsonl).is_file():
        eval_dataset = sft.Audio8TTSDataset(
            Path(cfg.eval_jsonl), tokenizer=processor.tokenizer, config=model.config,
            max_length=cfg.max_length, max_samples=None,
        )

    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=settings["batch_size"],
        per_device_eval_batch_size=settings["batch_size"],
        gradient_accumulation_steps=settings["grad_accum"],
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.epochs,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type="cosine",
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=cfg.logging_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=None,  # rotation is done by step number in the callback
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=cfg.save_steps if eval_dataset is not None else None,
        prediction_loss_only=True,  # never gather 155k-vocab logits during eval
        bf16=settings["precision"] == "bf16",
        fp16=settings["precision"] == "fp16",
        gradient_checkpointing=False,  # handled by enable_slow_checkpointing()
        optim=settings["optim"],
        dataloader_num_workers=cfg.num_workers,
        dataloader_pin_memory=torch.cuda.is_available(),
        remove_unused_columns=False,
        report_to=["tensorboard"] if _has_tensorboard() else "none",
        logging_dir=str(output_dir / "logs"),
        seed=cfg.seed,
        save_safetensors=True,
    )

    reference = cfg.clone_reference if cfg.clone_reference and Path(cfg.clone_reference["audio"]).is_file() else None

    class SampleAndRotate(TrainerCallback):
        def on_save(self, args, state, control, model=None, **kwargs):
            step = int(state.global_step)
            core = sft.actual_model(model)
            eval_loss = next(
                (entry["eval_loss"] for entry in reversed(state.log_history) if "eval_loss" in entry), None
            )
            header = f"step {step}" + (f" | eval_loss={eval_loss:.3f}" if eval_loss is not None else "")
            records: list[dict[str, Any]] = []
            if cfg.test_sentences:
                was_training = core.training
                core.eval()
                try:
                    records = write_samples(
                        core, processor, samples_dir / f"step_{step:07d}", list(cfg.test_sentences),
                        reference, cfg.sample_max_frames, header, lang=cfg.lang, lang_tag=cfg.lang_tag,
                    )
                except Exception as exc:  # samples must never stop training
                    log(f"sample generation failed at step {step}: {type(exc).__name__}: {exc}")
                finally:
                    core.train(was_training)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            with (samples_dir / "index.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": step, "eval_loss": eval_loss, "samples": records,
                                         "time": time.strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False) + "\n")
            removed = rotate_checkpoints(args.output_dir, cfg.keep_checkpoints)
            if cfg.hub is not None and cfg.hub_run:
                try:
                    cfg.hub.push_checkpoint(cfg.hub_run, Path(args.output_dir) / f"checkpoint-{step}")
                    cfg.hub.push_run_files(cfg.hub_run, samples_dir, "samples")
                    pruned = cfg.hub.prune_checkpoints(cfg.hub_run, cfg.hub_keep)
                    if pruned:
                        log(f"removed old Hub checkpoints {pruned}")
                except Exception as exc:  # a failed upload must not stop training
                    log(f"Hub backup failed at step {step}: {type(exc).__name__}: {exc}")
            log(f"checkpoint-{step} saved" + (f"; removed local {removed}" if removed else ""))
            return control

    class GpuMemoryLogger(TrainerCallback):
        """Adds VRAM usage to every log line (and TensorBoard) and prints the peak at each checkpoint."""

        def __init__(self):
            self.run_peak = 0.0

        def on_log(self, args, state, control, logs=None, **kwargs):
            stats = gpu_memory_stats(reset_peak=True)
            if stats and logs is not None:
                logs.update(stats)
                self.run_peak = max(self.run_peak, stats["gpu_mem_peak_gb"])

        def on_save(self, args, state, control, **kwargs):
            stats = gpu_memory_stats()
            if stats:
                import torch

                total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                peak = max(self.run_peak, stats["gpu_mem_peak_gb"])
                log(f"peak VRAM so far {peak:.1f} / {total:.1f} GB (reserved now {stats['gpu_mem_reserved_gb']:.1f} GB)")

    trainer = sft.Audio8TTSTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=partial(sft.collate_sft_examples, pad_token_id=int(model.config.pad_token_id)),
        slow_loss_weight=1.0,
        fast_loss_weight=1.0,
        callbacks=[SampleAndRotate()],
    )
    # forward() takes **kwargs, so Trainer assumes the loss is already normalized
    # for gradient accumulation; the repo's loss is a plain mean, so turn that off.
    trainer.model_accepts_loss_kwargs = False
    # First in the list, so the memory numbers are already in `logs` when the
    # TensorBoard and progress callbacks run.
    trainer.callback_handler.callbacks.insert(0, GpuMemoryLogger())

    steps_per_epoch = math.ceil(len(train_dataset) / (settings["batch_size"] * settings["grad_accum"]))
    total_steps = math.ceil(steps_per_epoch * cfg.epochs)
    resume = find_resume_checkpoint(output_dir)
    if cfg.hub is not None and cfg.hub_run:
        remote = cfg.hub.remote_checkpoints(cfg.hub_run)
        local_step = int(resume.name.split("-")[1]) if resume else -1
        if remote and remote[-1] > local_step:
            cfg.hub.download_latest_checkpoint(cfg.hub_run, output_dir)
            resume = find_resume_checkpoint(output_dir)
    log(
        f"train clips={len(train_dataset)} | steps/epoch={steps_per_epoch} | total steps={total_steps} | "
        f"checkpoint every {cfg.save_steps} steps"
    )
    log(f"resuming from {resume.name}" if resume else "no checkpoint yet; starting fresh")
    if resume and (resume / "scaler.pt").is_file() and settings["precision"] != "fp16":
        # fp16 checkpoints (T4) carry a loss-scaler state that a bf16/fp32 run cannot load.
        raise SystemExit(
            f"{resume.name} of this run was trained with fp16 (e.g. on a T4), but this GPU uses "
            f"{settings['precision']}. Continue it on the same kind of GPU, or start a new run "
            "(new RUN_NAME) on this GPU; mixing GPU types within one run makes it incomparable."
        )

    trainer.train(resume_from_checkpoint=str(resume) if resume else None)

    last = list_checkpoints(output_dir)
    if not last or last[-1][0] < trainer.state.global_step:
        log("saving the final step as a checkpoint ...")
        trainer._save_checkpoint(trainer.model, trial=None)
        trainer.callback_handler.on_save(trainer.args, trainer.state, trainer.control)
    final = find_resume_checkpoint(output_dir)
    log(f"training finished; final checkpoint: {final}")

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return final


def _has_tensorboard() -> bool:
    try:
        import tensorboard  # noqa: F401

        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Testing and export
# ---------------------------------------------------------------------------


def resolve_checkpoint(output_dir: str | Path, which: str | int | None) -> Path | None:
    """'latest' -> newest complete checkpoint, a number -> that step, 'base' -> None."""
    value = str(which if which is not None else "latest").strip().lower()
    if value in {"base", "none", ""}:
        return None
    if value == "latest":
        found = [p for _s, p in reversed(list_checkpoints(output_dir)) if checkpoint_is_complete(p)]
        if not found:
            raise FileNotFoundError(f"no complete checkpoint in {output_dir}")
        return found[0]
    path = Path(output_dir) / f"checkpoint-{int(value)}"
    if not path.is_dir():
        options = [s for s, _ in list_checkpoints(output_dir)]
        raise FileNotFoundError(f"{path.name} not found; available steps: {options}")
    return path


def load_for_inference(base_dir: str | Path, checkpoint: Path | None):
    """Base model (with its codec file) + fine-tuned weights from a Trainer checkpoint."""
    import torch
    from safetensors.torch import load_file

    dtype = inference_dtype()
    model = load_model(base_dir, dtype=dtype)
    if checkpoint is not None:
        state = load_file(str(Path(checkpoint) / "model.safetensors"))
        state = {k: v.to(dtype) if v.is_floating_point() else v for k, v in state.items()}
        result = model.load_state_dict(state, strict=False)
        param_names = {name for name, _ in model.named_parameters()}
        missing = [k for k in result.missing_keys if k in param_names]
        if missing:
            raise RuntimeError(f"checkpoint is missing {len(missing)} weights, e.g. {missing[:3]}")
        log(f"loaded weights from {Path(checkpoint).name}")
    model = model.eval().to(device_name())
    return model, load_processor(base_dir)


def training_progress(checkpoint: str | Path) -> tuple[int, int]:
    """(step reached, total steps planned) from a checkpoint's trainer_state.json."""
    state = json.loads((Path(checkpoint) / "trainer_state.json").read_text("utf-8"))
    return int(state.get("global_step", 0)), int(state.get("max_steps", 0))


MODEL_INFO_FILE = "audio8_finetune.json"


def read_model_info(model_dir: str | Path) -> dict[str, Any]:
    """What a fine-tuned model folder says about itself (languages, language tags), if anything."""
    path = Path(model_dir) / MODEL_INFO_FILE
    return json.loads(path.read_text("utf-8")) if path.is_file() else {}


def export_model(base_dir: str | Path, checkpoint: str | Path, export_dir: str | Path,
                 info: dict[str, Any] | None = None) -> Path:
    """Standalone bf16 model folder (code, tokenizer, codec, weights) loadable with AutoModel.

    ``info`` (e.g. ``{"languages": ["fa"], "lang_tag": True}``) is saved as audio8_finetune.json,
    so whoever uses the model knows whether to put "[fa] " in front of the text."""
    import torch
    from safetensors.torch import load_file, save_file

    base_dir, export_dir = Path(base_dir), Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    for item in base_dir.iterdir():
        if item.is_file() and item.name not in {"model.safetensors", "README.md", "NOTICE"} and not item.name.startswith("."):
            target = export_dir / item.name
            if not target.is_file() or target.stat().st_size != item.stat().st_size:
                shutil.copyfile(item, target)
    merged = load_file(str(base_dir / "model.safetensors"))
    tuned = load_file(str(Path(checkpoint) / "model.safetensors"))
    unknown = [k for k in tuned if k not in merged]
    if unknown:
        log(f"note: {len(unknown)} extra tensors in checkpoint ignored, e.g. {unknown[:2]}")
    for key in merged:
        if key in tuned:
            merged[key] = tuned[key]
    merged = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous() for k, v in merged.items()}
    temporary = export_dir / "model.safetensors.partial"
    save_file(merged, str(temporary), metadata={"format": "pt"})
    if info is not None:  # written before the weights, whose presence marks a complete export
        (export_dir / MODEL_INFO_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf-8")
    os.replace(temporary, export_dir / "model.safetensors")
    log(f"exported to {export_dir}")
    return export_dir
