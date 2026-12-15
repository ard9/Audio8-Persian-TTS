"""Builds notebooks/eval/Evaluate_v02_Unseen_Speakers.ipynb: the evaluation notebook that produced the
v0.2 numbers (CER/WER/SIM of audio8_fa, audio8_ckb_base, audio8_ckb_from_fa). FROZEN as it was run
(Dec 2026); new evaluations use scripts/eval/build_evaluate_notebook.py.
Run: python scripts/eval/build_evaluate_v02_notebook.py"""
import json, sys
def md(s): return {"cell_type":"markdown","metadata":{},"source":s.strip("\n").splitlines(True)}
def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n").splitlines(True)}
cells = [
md(r"""
# Evaluate Audio8 TTS on the unseen-speaker test set (Persian + Central Kurdish)

For every item of the Common Voice test set built earlier, each system clones the **reference voice** and reads the **target text**. Then:
- **CER / WER**: an ASR model transcribes the generated speech and is compared with the target text;
- **SIM**: speaker similarity (cosine of ECAPA speaker embeddings) between the generated speech and the **real** target recording of the same speaker.

The real target recordings are scored too (`ground_truth`), as the upper bound for CER and SIM.

**Runtime: GPU (T4).** Outputs are saved to the test-set dataset repo after every few items, so a disconnect only loses a few files: re-run all cells and finished items are skipped.
"""),
md("## 1. Settings"),
code(r"""
TESTSET_REPO = "ArminRahimi/audio8-unseen-speaker-testset"   # private dataset made by the first notebook
CODE_REPO = "https://github.com/ard9/Audio8-Persian-TTS"
SEED = 1234
MAX_FRAMES = 600          # ~28 s; targets are 3-10 s
TEMPERATURE = 0.8

# name, language, Hugging Face model, branch
SYSTEMS = [
    ("audio8_fa",          "fa",  "ArminRahimi/Audio8-TTS-Persian",        "main"),
    ("audio8_ckb_base",    "ckb", "ArminRahimi/Audio8-TTS-Kurdish-Sorani", "main"),
    ("audio8_ckb_from_fa", "ckb", "ArminRahimi/Audio8-TTS-Kurdish-Sorani", "from-persian"),
]

# ASR models for CER/WER
ASR = {
    "fa":  dict(model="openai/whisper-large-v3", generate_kwargs={"language": "persian", "task": "transcribe"}),
    "ckb": dict(model="facebook/mms-1b-all", mms_lang="ckb"),   # MMS (CTC) with the Central Kurdish adapter
    # alternative after access is granted: dict(model="PawanKrd/asr-large-ckb", generate_kwargs={})
}
SPK_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
"""),
md("## 2. Install, log in, get the code and the test set"),
code(r"""
import os, sys, subprocess
if not os.path.isdir("/content/Audio8-Persian-TTS"):
    subprocess.run(["git", "clone", "-q", "--depth", "1", CODE_REPO, "/content/Audio8-Persian-TTS"], check=True)
!pip -q install "transformers>=4.57,<5" accelerate safetensors soundfile num2fawords jiwer speechbrain huggingface_hub pandas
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
md("## 3. Synthesize with each Audio8 system (resumes after a disconnect)"),
code(r"""
import gc, torch, soundfile as sf
from pathlib import Path

def done_remote(system):
    try:
        fs = api.list_repo_files(TESTSET_REPO, repo_type="dataset")
    except Exception:
        return set()
    return {Path(f).stem for f in fs if f.startswith(f"outputs/{system}/") and f.endswith(".wav")}

def push(system):
    api.upload_folder(folder_path=f"{TS}/outputs/{system}", path_in_repo=f"outputs/{system}",
                      repo_id=TESTSET_REPO, repo_type="dataset", commit_message=f"outputs: {system}")

for system, lang, repo, rev in SYSTEMS:
    out = Path(TS) / "outputs" / system; out.mkdir(parents=True, exist_ok=True)
    have = done_remote(system) | {p.stem for p in out.glob("*.wav")}
    todo = [it for it in items[lang] if it["id"] not in have]
    print(f"== {system}: {len(items[lang]) - len(todo)} done, {len(todo)} to go")
    if not todo:
        continue
    model_dir = snapshot_download(repo, revision=rev)
    model, processor = fa.load_for_inference(model_dir, None)
    log = []
    for n, it in enumerate(todo, 1):
        idx = items[lang].index(it)
        audio, rate, finished = fa.synthesize(model, processor, it["target_text"],
            reference_audio=f"{TS}/{it['ref_audio']}", reference_text=it["ref_text"],
            max_frames=MAX_FRAMES, temperature=TEMPERATURE, seed=SEED + idx, lang=lang)
        sf.write(out / f"{it['id']}.wav", audio, rate)
        if not finished:
            print(f"  warning: {it['id']} hit MAX_FRAMES")
        if n % 10 == 0 or n == len(todo):
            push(system); print(f"  {n}/{len(todo)} saved")
    del model, processor; gc.collect(); torch.cuda.empty_cache()
"""),
md("Listen to a few outputs:"),
code(r"""
from IPython.display import Audio, display, Markdown
for system, lang, _, _ in SYSTEMS:
    it = items[lang][0]
    display(Markdown(f"**{system}** — {it['target_text']}"))
    display(Audio(f"{TS}/outputs/{system}/{it['id']}.wav"))
display(Markdown("**reference voice (fa)**")); display(Audio(f"{TS}/{items['fa'][0]['ref_audio']}"))
display(Markdown("**real target (fa)**")); display(Audio(f"{TS}/{items['fa'][0]['target_audio']}"))
"""),
md(r"""
## 4. F5-TTS (Central Kurdish) — inspect first

The Kurdish F5-TTS models (`aranemini/central-kurdish-tts`) come with their own `infer.py`. Run this cell and **send the printed output**, so that the synthesis cell for F5-TTS can be written for that script.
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
md("## 5. Metrics: CER / WER and speaker similarity"),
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
def emb(path):
    with torch.no_grad():
        return torch.nn.functional.normalize(spk.encode_batch(wav16(path).unsqueeze(0).to(dev)).squeeze(), dim=0).cpu()

rows = []
for lang in ["fa", "ckb"]:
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
    systems = ["ground_truth"] + [s for s, l, _, _ in SYSTEMS if l == lang]
    for it in items[lang]:
        e_real = emb(f"{TS}/{it['target_audio']}")
        for system in systems:
            path = f"{TS}/{it['target_audio']}" if system == "ground_truth" else f"{TS}/outputs/{system}/{it['id']}.wav"
            if not os.path.isfile(path):
                continue
            hyp = asr_text(wav16(path).numpy())
            ref_t, hyp_t = clean(it["target_text"], lang), clean(hyp, lang)
            sim = float(e_real @ emb(path)) if system != "ground_truth" else float(e_real @ emb(f"{TS}/{it['ref_audio']}"))
            rows.append(dict(lang=lang, system=system, id=it["id"], speaker=it["speaker"], gender=it["gender"],
                             cer=jiwer.cer(ref_t, hyp_t), wer=jiwer.wer(ref_t, hyp_t), sim=sim,
                             target=ref_t, asr=hyp_t))
    for v in ["pipe", "mms", "mms_proc"]:
        globals().pop(v, None)
    gc.collect(); torch.cuda.empty_cache()

res = pd.DataFrame(rows)
res.to_csv(f"{TS}/results_items.csv", index=False, encoding="utf-8")
"""),
md("## 6. Summary (mean ± 95% CI over items) and upload"),
code(r"""
def ci(x): return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
summ = (res.groupby(["lang", "system"])
          .agg(n=("cer", "size"), CER=("cer", "mean"), CER_ci=("cer", ci), WER=("wer", "mean"),
               SIM=("sim", "mean"), SIM_ci=("sim", ci))
          .reset_index())
summ[["CER", "CER_ci", "WER"]] *= 100
summ.to_csv(f"{TS}/results_summary.csv", index=False)
print("CER/WER in %. SIM for ground_truth = real target vs. reference clip (same speaker).")
print(summ.round(3).to_string(index=False))
print("\nPer gender:")
print((res.groupby(["lang", "system", "gender"])[["cer", "sim"]].mean().round(3)).to_string())
for f in ["results_items.csv", "results_summary.csv"]:
    api.upload_file(path_or_fileobj=f"{TS}/{f}", path_in_repo=f, repo_id=TESTSET_REPO, repo_type="dataset",
                    commit_message="evaluation results")
"""),
]
NOTEBOOK = "eval/Evaluate_v02_Unseen_Speakers.ipynb"
METADATA = {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}


def render():
    nb = {"cells": cells, "metadata": METADATA, "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    from pathlib import Path
    out = Path(__file__).resolve().parents[2] / "notebooks" / NOTEBOOK
    out.write_text(render(), encoding="utf-8")
    print("wrote", out)
