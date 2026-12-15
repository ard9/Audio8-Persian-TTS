"""Builds notebooks/eval/Evaluate_Unseen_Speakers.ipynb: evaluation of every Audio8 system (v0.2
models, the untuned Audio8, and the six experiment-v3 runs) on the private unseen-speaker test set.

Compared with the frozen v0.2 notebook it adds: v3 runs read straight from the training repos,
language tags, a record of which checkpoint produced each output folder, cached metrics (only new
outputs are scored), and the voice-cloning diagnosis (different-speaker baseline, gap, outputs_alike).
Run: python scripts/eval/build_evaluate_notebook.py
"""
import json


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


cells = [
md(r"""
# Evaluate Audio8 TTS on the unseen-speaker test set (Persian + Central Kurdish)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ard9/Audio8-Persian-TTS/blob/main/notebooks/eval/Evaluate_Unseen_Speakers.ipynb)

The test set (private dataset `audio8-unseen-speaker-testset`, made by `Build_Unseen_Speaker_Testset.ipynb`) has 50 items per language: 10 Common Voice speakers (5 female, 5 male) from the `test`/`dev` splits, each with 1 reference clip and 5 target sentences. No model was trained on these speakers or sentences.

Each system clones the **reference voice** and reads the **target text**. Then:
- **CER / WER**: an ASR model (Whisper-large-v3 for Persian, MMS-1B with the Central Kurdish adapter) transcribes the output; compared with the target text.
- **SIM**: cosine similarity of ECAPA speaker embeddings between the output and the **real** recording of the target sentence.
- **Voice-cloning diagnosis**: SIM against the same speaker vs. against *other* speakers of the same gender (`gap`; about 0 means the reference voice is ignored), and how alike the outputs for *different* speakers are (`outputs_alike`; high means one fixed voice for everyone). The row `ground_truth` gives the same numbers for the real recordings, and `different_speaker_same_gender` is the chance level.

**Systems:** the v0.2 models, the original Audio8 without fine-tuning (`audio8_untuned`), and the six runs of experiment v3 (their final checkpoints, read from the private training repos). A v3 run that does not exist yet or has not finished is skipped with a message, so you can run this notebook after each run.

**Resume:** outputs are uploaded to the test-set repo every 10 items, with a `model.json` naming the checkpoint that made them; metrics are cached in `results_items.csv`, so only new outputs are scored. After a disconnect, run all cells again.

**Runtime: GPU (T4).**
"""),
md("## 1. Settings"),
code(r"""
TESTSET_REPO = "ArminRahimi/audio8-unseen-speaker-testset"   # private
CODE_REPO = "https://github.com/ard9/Audio8-Persian-TTS"
CODE_BRANCH = "main"
HF_USERNAME = "ArminRahimi"
SEED = 1234
MAX_FRAMES = 600          # ~28 s; targets are 3-10 s
TEMPERATURE = 0.8

FA_TRAIN, FA_DATA = f"{HF_USERNAME}/audio8-fa-training", f"{HF_USERNAME}/audio8-fa-codes"
CKB_TRAIN, CKB_DATA = f"{HF_USERNAME}/audio8-ckb-training", f"{HF_USERNAME}/audio8-ckb-codes"
# name -> how to get the model. langs: the test-set languages it is evaluated on.
# lang_tag: the model was trained with "[fa] " / "[ckb] " in front of the text.
SYSTEMS = {
    # v0.2 (published models)
    "audio8_fa":          dict(langs=["fa"],  source="hub", repo=f"{HF_USERNAME}/Audio8-TTS-Persian", revision="main"),
    "audio8_ckb_base":    dict(langs=["ckb"], source="hub", repo=f"{HF_USERNAME}/Audio8-TTS-Kurdish-Sorani", revision="main"),
    "audio8_ckb_from_fa": dict(langs=["ckb"], source="hub", repo=f"{HF_USERNAME}/Audio8-TTS-Kurdish-Sorani", revision="from-persian"),
    # the original Audio8, not fine-tuned: the reference point for voice cloning
    "audio8_untuned":     dict(langs=["fa", "ckb"], source="base"),
    # experiment v3 (final checkpoints from the private training repos)
    "v3_1_fa_base":         dict(langs=["fa"],  source="run", run="fa_v3_base",             train_repo=FA_TRAIN,  data_repo=FA_DATA,  lang_tag=False),
    "v3_2_ckb_base":        dict(langs=["ckb"], source="run", run="ckb_v3_base",            train_repo=CKB_TRAIN, data_repo=CKB_DATA, lang_tag=False),
    "v3_3_ckb_from_fa":     dict(langs=["ckb"], source="run", run="ckb_v3_from_fa",         train_repo=CKB_TRAIN, data_repo=CKB_DATA, lang_tag=False),
    "v3_4_fa_tag":          dict(langs=["fa"],  source="run", run="fa_v3_tag",              train_repo=FA_TRAIN,  data_repo=FA_DATA,  lang_tag=True),
    "v3_5_ckb_tag_from_fa": dict(langs=["ckb"], source="run", run="ckb_v3_tag_from_fa_tag", train_repo=CKB_TRAIN, data_repo=CKB_DATA, lang_tag=True),
    "v3_6_joint_tag":       dict(langs=["fa", "ckb"], source="run", run="joint_v3_tag",     train_repo=CKB_TRAIN, data_repo=CKB_DATA, lang_tag=True),
}
RUN_SYSTEMS = list(SYSTEMS)     # or a subset, e.g. ["v3_1_fa_base"]
ALLOW_UNFINISHED = False        # True: evaluate a v3 run before its last step (folder gets a "_partial" suffix)

ASR = {
    "fa":  dict(model="openai/whisper-large-v3", generate_kwargs={"language": "persian", "task": "transcribe"}),
    "ckb": dict(model="facebook/mms-1b-all", mms_lang="ckb"),   # PawanKrd/asr-large-ckb is gated
}
SPK_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
"""),
md("""
## 2. Install, log in, get the code and the test set

> If an `ImportError` about `huggingface_hub` appears after the install: **Runtime → Restart session**, then run this cell again (the old version was still loaded in memory).
"""),
code(r"""
import os, sys, subprocess
if not os.path.isdir("/content/Audio8-Persian-TTS"):
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", CODE_BRANCH, CODE_REPO, "/content/Audio8-Persian-TTS"], check=True)
!pip -q install "transformers>=4.57,<5" accelerate safetensors soundfile num2fawords jiwer speechbrain pandas "huggingface_hub>=0.34,<1.0"
sys.path.insert(0, "/content/Audio8-Persian-TTS/src")
import fa_tools as fa
from huggingface_hub import login, snapshot_download, HfApi
login()
api = HfApi()
TS = snapshot_download(TESTSET_REPO, repo_type="dataset", local_dir="/content/testset")
import json, pandas as pd
items = {lang: [json.loads(l) for l in open(f"{TS}/{lang}.jsonl", encoding="utf-8")] for lang in ["fa", "ckb"]}
print({k: len(v) for k, v in items.items()})
"""),
md("## 3. Get each model and synthesize (resumes after a disconnect)"),
code(r"""
import gc, shutil, time, torch, soundfile as sf
from pathlib import Path

MODELS = Path("/content/models")
BASE = MODELS / "audio8_base"

def base_dir():
    if not (BASE / "codec.pth").is_file():
        for repo_id in ("Audio8/Audio8-TTS-Preview-0.6b", "Edge0/Audio8-TTS-Preview-0.6b"):
            try:
                snapshot_download(repo_id, local_dir=str(BASE)); break
            except Exception as exc:
                print(f"{repo_id}: {exc}")
        else:
            raise SystemExit("❌ Could not download the base model.")
    return BASE

def get_model(name, spec):
    # (model folder, folder name for the outputs, record of what was used) or None to skip.
    if spec["source"] == "hub":
        d = snapshot_download(spec["repo"], revision=spec.get("revision"))
        return d, name, {"source": "hub", "repo": spec["repo"], "revision": spec.get("revision"), "lang_tag": False}
    if spec["source"] == "base":
        return base_dir(), name, {"source": "base", "repo": "Audio8/Audio8-TTS-Preview-0.6b", "lang_tag": False}
    out = MODELS / name
    if not (out / "model.safetensors").is_file():
        hub = fa.HubStore(spec["data_repo"], spec["train_repo"], data_private=spec["data_repo"] == CKB_DATA)
        weights = hub.download_checkpoint_weights(spec["run"], MODELS / "_weights" / name)
        if weights is None:
            print(f"⏭️ {name}: run {spec['run']} has no checkpoint yet"); return None
        step, total = fa.training_progress(weights)
        if step < total and not ALLOW_UNFINISHED:
            print(f"⏭️ {name}: run {spec['run']} is at step {step} of {total} (not finished)")
            shutil.rmtree(weights.parent, ignore_errors=True); return None
        fa.export_model(base_dir(), weights, out, info={"run": spec["run"], "checkpoint": weights.name, "step": step,
                        "max_steps": total, "languages": spec["langs"], "lang_tag": spec.get("lang_tag", False)})
        shutil.rmtree(weights.parent, ignore_errors=True)
    info = fa.read_model_info(out)
    folder = name + ("_partial" if info["step"] < info["max_steps"] else "")
    return out, folder, {"source": "run", "train_repo": spec["train_repo"], **info}

def remote_wavs(folder):
    try:
        fs = api.list_repo_files(TESTSET_REPO, repo_type="dataset")
    except Exception:
        return set()
    return {Path(f).stem for f in fs if f.startswith(f"outputs/{folder}/") and f.endswith(".wav")}

def push(folder):
    api.upload_folder(folder_path=f"{TS}/outputs/{folder}", path_in_repo=f"outputs/{folder}",
                      repo_id=TESTSET_REPO, repo_type="dataset", commit_message=f"outputs: {folder}")

FOLDERS = {}   # system name -> output folder that was used
for name in RUN_SYSTEMS:
    spec = SYSTEMS[name]
    got = get_model(name, spec)
    if got is None:
        continue
    model_dir, folder, record = got
    FOLDERS[name] = folder
    out = Path(TS) / "outputs" / folder; out.mkdir(parents=True, exist_ok=True)
    old = out / "model.json"
    if old.is_file():
        prev = json.loads(old.read_text())
        if prev.get("checkpoint") != record.get("checkpoint") or prev.get("revision") != record.get("revision"):
            raise SystemExit(f"❌ outputs/{folder} was made with {prev.get('checkpoint') or prev.get('revision')}, "
                             f"now {record.get('checkpoint') or record.get('revision')}: rename or delete that folder first.")
    else:
        old.write_text(json.dumps({**record, "made": time.strftime("%Y-%m-%d")}, indent=1))
        push(folder)   # record which model made the outputs, also for folders made earlier
    have = remote_wavs(folder) | {p.stem for p in out.glob("*.wav")}
    todo = [(lang, i, it) for lang in spec["langs"] for i, it in enumerate(items[lang]) if it["id"] not in have]
    print(f"== {name} → outputs/{folder}: {sum(len(items[l]) for l in spec['langs']) - len(todo)} done, {len(todo)} to go")
    if not todo:
        continue
    model, processor = fa.load_for_inference(model_dir, None)
    for n, (lang, idx, it) in enumerate(todo, 1):
        audio, rate, finished = fa.synthesize(model, processor, it["target_text"],
            reference_audio=f"{TS}/{it['ref_audio']}", reference_text=it["ref_text"],
            max_frames=MAX_FRAMES, temperature=TEMPERATURE, seed=SEED + idx, lang=lang,
            lang_tag=record.get("lang_tag", False))
        sf.write(out / f"{it['id']}.wav", audio, rate)
        if not finished:
            print(f"  warning: {it['id']} hit MAX_FRAMES")
        if n % 10 == 0 or n == len(todo):
            push(folder); print(f"  {n}/{len(todo)} saved")
    del model, processor; gc.collect(); torch.cuda.empty_cache()
for name in SYSTEMS:   # outputs made in earlier sessions are scored and summarized too
    for folder in (name, name + "_partial"):
        if name not in FOLDERS and (Path(TS) / "outputs" / folder).is_dir():
            FOLDERS[name] = folder
print("folders:", FOLDERS)
"""),
md("""
## 4. Listen: one female and one male speaker per language

For each: the reference voice, then every system. **Listen to the voice, not only the words**: does the output sound like the reference speaker (gender, pitch, timbre)? The untuned Audio8 mispronounces Persian and Kurdish; for it only the voice matters.
"""),
code(r"""
from IPython.display import Audio, display, Markdown
for lang in ["fa", "ckb"]:
    for gender in ["female", "male"]:
        it = next(x for x in items[lang] if x["gender"] == gender)
        display(Markdown(f"### {it['id']} ({gender}) — {it['target_text']}"))
        display(Markdown("reference voice")); display(Audio(f"{TS}/{it['ref_audio']}"))
        for name, folder in FOLDERS.items():
            p = f"{TS}/outputs/{folder}/{it['id']}.wav"
            if lang in SYSTEMS[name]["langs"] and os.path.isfile(p):
                display(Markdown(name)); display(Audio(p))
"""),
md("## 5. Metrics: CER / WER and speaker similarity (only new outputs are scored)"),
code(r"""
import re, unicodedata, numpy as np, jiwer, torchaudio
from transformers import pipeline
from speechbrain.inference.speaker import EncoderClassifier

def clean(text, lang):
    t = fa.normalize_text(text, lang)
    t = "".join(" " if unicodedata.category(c).startswith("P") else c for c in t)
    t = t.replace("‌", "").replace("‍", "")
    return re.sub(r"\s+", " ", t).strip()

def wav16(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x.mean(1))
    return torchaudio.functional.resample(x, sr, 16000) if sr != 16000 else x

dev = "cuda" if torch.cuda.is_available() else "cpu"
spk = EncoderClassifier.from_hparams(SPK_MODEL, savedir="/content/ecapa", run_opts={"device": dev})
EMB = {}
def emb(path):
    if path not in EMB:
        with torch.no_grad():
            EMB[path] = torch.nn.functional.normalize(spk.encode_batch(wav16(path).unsqueeze(0).to(dev)).squeeze(), dim=0).cpu()
    return EMB[path]

CACHE = f"{TS}/results_items.csv"
cached = pd.read_csv(CACHE) if os.path.isfile(CACHE) else pd.DataFrame(columns=["lang", "system", "id"])
if "folder" not in cached.columns:      # results of the v0.2 notebook: folder name = system name
    cached["folder"] = cached["system"]
done = set(zip(cached["folder"], cached["id"]))
all_folders = {"ground_truth": None, **{n: f for n, f in FOLDERS.items()}}

rows = []
for lang in ["fa", "ckb"]:
    jobs = []
    for it in items[lang]:
        if ("ground_truth", it["id"]) not in done:
            jobs.append(("ground_truth", "ground_truth", it, f"{TS}/{it['target_audio']}"))
        for name, folder in FOLDERS.items():
            p = f"{TS}/outputs/{folder}/{it['id']}.wav"
            if lang in SYSTEMS[name]["langs"] and os.path.isfile(p) and (folder, it["id"]) not in done:
                jobs.append((name, folder, it, p))
    print(f"{lang}: {len(jobs)} outputs to score")
    if not jobs:
        continue
    cfg = ASR[lang]
    if "mms_lang" in cfg:
        from transformers import Wav2Vec2ForCTC, AutoProcessor
        mms_proc = AutoProcessor.from_pretrained(cfg["model"]); mms_proc.tokenizer.set_target_lang(cfg["mms_lang"])
        mms = Wav2Vec2ForCTC.from_pretrained(cfg["model"]); mms.load_adapter(cfg["mms_lang"]); mms = mms.to(dev).eval()
        def asr_text(x):
            inp = mms_proc(x, sampling_rate=16000, return_tensors="pt").to(dev)
            with torch.no_grad():
                ids = torch.argmax(mms(**inp).logits, dim=-1)[0]
            return mms_proc.decode(ids)
    else:
        pipe = pipeline("automatic-speech-recognition", model=cfg["model"], device=0 if dev == "cuda" else -1,
                        torch_dtype=torch.float16 if dev == "cuda" else torch.float32)
        def asr_text(x):
            return pipe(x, generate_kwargs=cfg.get("generate_kwargs") or None)["text"]
    for name, folder, it, path in jobs:
        hyp = asr_text(wav16(path).numpy())
        ref_t, hyp_t = clean(it["target_text"], lang), clean(hyp, lang)
        other = f"{TS}/{it['ref_audio']}" if name == "ground_truth" else f"{TS}/{it['target_audio']}"
        rows.append(dict(lang=lang, system=name, folder=folder, id=it["id"], speaker=it["speaker"], gender=it["gender"],
                         cer=jiwer.cer(ref_t, hyp_t), wer=jiwer.wer(ref_t, hyp_t), sim=float(emb(path) @ emb(other)),
                         target=ref_t, asr=hyp_t))
    for v in ["pipe", "mms", "mms_proc"]:
        globals().pop(v, None)
    gc.collect(); torch.cuda.empty_cache()

res = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True)
res.to_csv(CACHE, index=False, encoding="utf-8")
print("scored now:", len(rows), "| total rows:", len(res))
"""),
md("""
## 6. Summary, voice-cloning diagnosis and upload

* `CER`, `WER` in %, mean ± 95% CI over items. `SIM` for `ground_truth` = real target vs. the reference clip (same speaker).
* Diagnosis (cosine of speaker embeddings, against the **real** target recordings): `same_speaker`, `other_same_gender`, `other_other_gender`, `gap = same_speaker − other_same_gender`, `outputs_alike` = mean similarity between the outputs of *different* speakers. The row `different_speaker_same_gender` is the chance level of SIM.
"""),
code(r"""
import itertools
def ci(x): return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
current = res[res.folder.isin(["ground_truth"] + list(FOLDERS.values()) + list(SYSTEMS))]
summ = (current.groupby(["lang", "system", "folder"])
          .agg(n=("cer", "size"), CER=("cer", "mean"), CER_ci=("cer", ci), WER=("wer", "mean"),
               SIM=("sim", "mean"), SIM_ci=("sim", ci))
          .reset_index())
summ[["CER", "CER_ci", "WER"]] *= 100

diag = []
for lang in ["fa", "ckb"]:
    its = items[lang]
    spk_of = {it["id"]: it["speaker"] for it in its}
    gender = {it["speaker"]: it["gender"] for it in its}
    real = {it["id"]: emb(f"{TS}/{it['target_audio']}") for it in its}
    def stats(name, folder, vecs):
        own, same_g, diff_g = [], [], []
        for i, v in vecs.items():
            for j, r in real.items():
                s = float(v @ r)
                if spk_of[j] == spk_of[i]:
                    if not (name == "ground_truth" and i == j): own.append(s)
                elif gender[spk_of[j]] == gender[spk_of[i]]: same_g.append(s)
                else: diff_g.append(s)
        alike = [float(vecs[a] @ vecs[b]) for a, b in itertools.combinations(vecs, 2) if spk_of[a] != spk_of[b]]
        diag.append(dict(lang=lang, system=name, folder=folder, n=len(vecs), same_speaker=np.mean(own),
                         other_same_gender=np.mean(same_g), other_other_gender=np.mean(diff_g),
                         gap=np.mean(own) - np.mean(same_g), outputs_alike=np.mean(alike)))
    stats("ground_truth", "ground_truth", real)
    diag.append(dict(lang=lang, system="different_speaker_same_gender", folder="-", n=len(its),
                     same_speaker=diag[-1]["other_same_gender"]))
    for name, folder in FOLDERS.items():
        if lang in SYSTEMS[name]["langs"]:
            vecs = {it["id"]: emb(f"{TS}/outputs/{folder}/{it['id']}.wav") for it in its
                    if os.path.isfile(f"{TS}/outputs/{folder}/{it['id']}.wav")}
            if vecs:
                stats(name, folder, vecs)
diag = pd.DataFrame(diag)

summ.to_csv(f"{TS}/results_summary.csv", index=False)
diag.to_csv(f"{TS}/results_diagnosis.csv", index=False)
print(summ.round(3).to_string(index=False))
print("\nVoice-cloning diagnosis:")
print(diag.round(3).to_string(index=False))
print("\nPer gender (CER, SIM):")
print(current.groupby(["lang", "system", "gender"])[["cer", "sim"]].mean().round(3).to_string())
print("\nMarkdown table for docs/EXPERIMENT_LOG.md:")
t = summ.merge(diag[["lang", "folder", "gap", "outputs_alike"]], on=["lang", "folder"], how="left")
print("| lang | system | n | CER % | WER % | SIM | gap | outputs_alike |\n|---|---|---|---|---|---|---|---|")
for _, r in t.iterrows():
    print(f"| {r.lang} | {r.folder} | {r.n} | {r.CER:.2f} ± {r.CER_ci:.2f} | {r.WER:.1f} | {r.SIM:.3f} | {r.gap:.3f} | {r.outputs_alike:.3f} |")
for f in ["results_items.csv", "results_summary.csv", "results_diagnosis.csv"]:
    api.upload_file(path_or_fileobj=f"{TS}/{f}", path_in_repo=f, repo_id=TESTSET_REPO, repo_type="dataset",
                    commit_message="evaluation results")
print("✅ uploaded to", TESTSET_REPO)
"""),
md(r"""
## 7. F5-TTS (Central Kurdish) — inspect first (comparison still open)

The Kurdish F5-TTS models (`aranemini/central-kurdish-tts`) come with their own `infer.py`. Run this cell and send the printed output, so the synthesis cell for F5-TTS can be written for that script.
"""),
code(r"""
F5_DIR = snapshot_download("aranemini/central-kurdish-tts", local_dir="/content/f5_ckb",
                           allow_patterns=["*.py", "*.txt", "*.md", "*.json", "*.yaml", "*.toml"])
for root, _, files in os.walk(F5_DIR):
    for f in sorted(files):
        if not root.split("/")[-1].startswith("."):
            print(os.path.relpath(os.path.join(root, f), F5_DIR))
print("\n===== infer.py =====")
print(open(f"{F5_DIR}/infer.py", encoding="utf-8").read()[:6000])
print("\nall files in repo:", api.list_repo_files("aranemini/central-kurdish-tts"))
"""),
]

NOTEBOOK = "eval/Evaluate_Unseen_Speakers.ipynb"
METADATA = {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"},
            "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}


def render():
    nb = {"cells": cells, "metadata": METADATA, "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    from pathlib import Path
    out = Path(__file__).resolve().parents[2] / "notebooks" / NOTEBOOK
    out.write_text(render(), encoding="utf-8")
    print("wrote", out)
