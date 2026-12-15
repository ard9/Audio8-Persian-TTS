"""Builds notebooks/eval/Build_Unseen_Speaker_Testset.ipynb: the notebook that made the private
unseen-speaker test set (ArminRahimi/audio8-unseen-speaker-testset). Kept as it was run (Dec 2026).
Run: python scripts/eval/build_testset_notebook.py"""
import json

def md(s): return {"cell_type":"markdown","metadata":{},"source":s.strip("\n").splitlines(True)}
def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n").splitlines(True)}

cells = [
md(r"""
# Unseen-speaker test set from Common Voice 17.0 (Persian + Central Kurdish)

This notebook builds a fixed test set for evaluating Audio8 TTS (and F5-TTS) on **speakers the models never saw**.

For each language it selects **10 speakers** from the Common Voice **test and dev** splits (5 female, 5 male when possible). For each speaker:
- **1 reference clip** (prompt audio + its transcript), given to the model for voice cloning;
- **5 target clips**: the model synthesizes their text with the reference voice, and the real recording is the ground truth for CER, speaker similarity and MOS.

Total per language: 10 speakers × 5 targets = **50 test items**.

Filters: `up_votes ≥ 2`, `down_votes = 0`, 4–25 words, duration 3–10 s. Selection uses a fixed seed, so re-running gives the same set.

**Source:** Common Voice 17.0 (CC0), via the Hugging Face mirror `fsicoli/common_voice_17_0`. No GPU needed: use a CPU runtime.
"""),
md("## 1. Settings"),
code(r"""
LANGS = ["fa", "ckb"]          # Persian, Central Kurdish (Sorani)
SPLITS = ["test", "dev"]       # Common Voice splits to draw speakers from (none of CV was used in training)
N_SPEAKERS = 10                # final speakers per language
N_CANDIDATES = 16              # candidates you listen to (step 4) before the final pick
N_TARGETS = 5                  # target clips per speaker
MIN_SEC, MAX_SEC = 3.0, 10.0
MIN_WORDS, MAX_WORDS = 4, 25
SEED = 1234
SRC_REPO = "fsicoli/common_voice_17_0"
OUT_REPO = "ArminRahimi/audio8-unseen-speaker-testset"   # private dataset repo for the result
"""),
md("## 2. Install and log in (token with write access, to save the test set)"),
code(r"""
!pip -q install -U huggingface_hub pandas soundfile
!apt-get -qq install -y ffmpeg > /dev/null
from huggingface_hub import login
login()
"""),
md("## 3. Read transcripts and pick candidate speakers"),
code(r"""
import pandas as pd, random, re, os, tarfile, subprocess, json, io
from huggingface_hub import hf_hub_download, HfApi
api = HfApi()

def load_tsv(lang):
    parts = []
    for sp in SPLITS:
        p = hf_hub_download(SRC_REPO, f"transcript/{lang}/{sp}.tsv", repo_type="dataset")
        parts.append(pd.read_csv(p, sep="\t", quoting=3, dtype=str, keep_default_na=False).assign(cv_split=sp))
    df = pd.concat(parts, ignore_index=True)
    df["up_votes"] = pd.to_numeric(df["up_votes"], errors="coerce").fillna(0).astype(int)
    df["down_votes"] = pd.to_numeric(df["down_votes"], errors="coerce").fillna(0).astype(int)
    return df

def gender_of(g):
    g = (g or "").lower()
    return "female" if g.startswith("female") else "male" if g.startswith("male") else "unknown"

cand = {}
for lang in LANGS:
    df = load_tsv(lang)
    n_all = len(df)
    df["n_words"] = df["sentence"].str.split().str.len()
    df = df[(df.up_votes >= 2) & (df.down_votes == 0) & df.n_words.between(MIN_WORDS, MAX_WORDS)]
    df = df.drop_duplicates("path")
    df["g"] = df["gender"].map(gender_of)
    # speakers with enough usable clips (extra clips because some fail the duration filter)
    counts = df.groupby("client_id").size()
    ok = counts[counts >= N_TARGETS + 2].index
    spk = df[df.client_id.isin(ok)].groupby("client_id")["g"].first()
    rng = random.Random(f"{SEED}-{lang}")
    by_g = {g: sorted(spk[spk == g].index) for g in ["female", "male", "unknown"]}
    for g in by_g: rng.shuffle(by_g[g])
    half = N_CANDIDATES // 2
    pick = by_g["female"][:half] + by_g["male"][:half]
    pick += [s for s in by_g["unknown"] + by_g["female"][half:] + by_g["male"][half:] if s not in pick][: N_CANDIDATES - len(pick)]
    rows = []
    for i, s in enumerate(pick):
        clips = df[df.client_id == s].sort_values("path")
        clips = clips.sample(frac=1, random_state=SEED).head(12)   # up to 12 clips per candidate
        rows.append(clips.assign(spk=f"{lang.upper()}_C{i+1:02d}"))
    cand[lang] = pd.concat(rows)
    print(f"{lang}: {n_all} clips in {'+'.join(SPLITS)}; {len(ok)} speakers with ≥{N_TARGETS+2} usable clips "
          f"({len(by_g['female'])} F / {len(by_g['male'])} M / {len(by_g['unknown'])} unknown); "
          f"candidates: {len(pick)} ({sum(spk[pick]=='female')} F / {sum(spk[pick]=='male')} M)")
"""),
md("## 4. Extract only the needed clips, convert to 24 kHz WAV, measure duration"),
code(r"""
import soundfile as sf
WORK = "/content/cv_test"; os.makedirs(WORK, exist_ok=True)

def tar_files(lang):
    fs = api.list_repo_files(SRC_REPO, repo_type="dataset")
    return sorted(f for f in fs if any(f.startswith(f"audio/{lang}/{sp}/") for sp in SPLITS) and f.endswith(".tar"))

for lang in LANGS:
    need = set(cand[lang]["path"])
    found = {}
    for tf in tar_files(lang):
        p = hf_hub_download(SRC_REPO, tf, repo_type="dataset")
        with tarfile.open(p) as t:
            for m in t:
                name = os.path.basename(m.name)
                if name in need and name not in found:
                    mp3 = os.path.join(WORK, lang, "mp3", name); os.makedirs(os.path.dirname(mp3), exist_ok=True)
                    with open(mp3, "wb") as f: f.write(t.extractfile(m).read())
                    found[name] = mp3
        print(lang, tf, "->", len(found), "/", len(need)); 
        if len(found) == len(need): break
    durs = {}
    for name, mp3 in found.items():
        wav = os.path.join(WORK, lang, "wav", name.replace(".mp3", ".wav")); os.makedirs(os.path.dirname(wav), exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3, "-ac", "1", "-ar", "24000", wav], check=True)
        info = sf.info(wav); durs[name] = info.frames / info.samplerate
    c = cand[lang]
    c["wav"] = c["path"].map(lambda n: os.path.join(WORK, lang, "wav", n.replace(".mp3", ".wav")))
    c["dur"] = c["path"].map(durs)
    cand[lang] = c[c.dur.between(MIN_SEC, MAX_SEC)]
    print(lang, "clips within", MIN_SEC, "-", MAX_SEC, "s:", len(cand[lang]))
"""),
md(r"""
## 5. Listen and reject bad candidates

For each candidate speaker this plays the **reference clip** (the longest clip between 4 and 10 s). Reject a speaker if the reference is noisy, clipped, has music or another voice, or the speaker clearly reads a different text. Put rejected IDs into `REJECT` in the next cell.
"""),
code(r"""
from IPython.display import Audio, display, Markdown
def choose_ref(clips):
    pool = clips[clips.dur.between(4.0, MAX_SEC)]
    return (pool if len(pool) else clips).sort_values("dur", ascending=False).iloc[0]

for lang in LANGS:
    for spk, clips in cand[lang].groupby("spk"):
        if len(clips) < N_TARGETS + 1:
            display(Markdown(f"**{spk}**: only {len(clips)} usable clips → skipped automatically")); continue
        r = choose_ref(clips)
        display(Markdown(f"**{spk}** ({clips.g.iloc[0]}, {len(clips)} clips) — ref {r.dur:.1f}s: {r.sentence}"))
        display(Audio(r.wav))
"""),
code(r"""
REJECT = []   # e.g. ["FA_C03", "CKB_C07"]
"""),
md("## 6. Final selection and manifest"),
code(r"""
manifest = {}
for lang in LANGS:
    items, spk_rows = [], []
    rng = random.Random(f"{SEED}-{lang}-final")
    groups = {s: c for s, c in cand[lang].groupby("spk") if s not in REJECT and len(c) >= N_TARGETS + 1}
    fem = [s for s, c in sorted(groups.items()) if c.g.iloc[0] == "female"]
    mal = [s for s, c in sorted(groups.items()) if c.g.iloc[0] == "male"]
    unk = [s for s, c in sorted(groups.items()) if c.g.iloc[0] == "unknown"]
    half = N_SPEAKERS // 2
    chosen = fem[:half] + mal[:half]
    chosen += [s for s in fem[half:] + mal[half:] + unk if s not in chosen][: N_SPEAKERS - len(chosen)]
    for k, s in enumerate(chosen):
        c = groups[s]; ref = choose_ref(c)
        tg = c[(c.path != ref.path) & (c.sentence != ref.sentence)].drop_duplicates("sentence")
        tg = tg.sample(n=min(N_TARGETS, len(tg)), random_state=SEED).sort_values("path")
        sid = f"{lang}_spk{k+1:02d}"
        spk_rows.append(dict(speaker=sid, gender=c.g.iloc[0], candidate=s))
        for j, t in enumerate(tg.itertuples()):
            items.append(dict(id=f"{sid}_{j+1}", lang=lang, speaker=sid, gender=c.g.iloc[0],
                ref_audio=f"{lang}/ref/{sid}.wav", ref_text=ref.sentence, ref_cv_path=ref.path, cv_split=ref.cv_split, ref_dur=round(float(ref.dur), 2),
                target_audio=f"{lang}/target/{sid}_{j+1}.wav", target_text=t.sentence, target_cv_path=t.path, target_dur=round(float(t.dur), 2)))
    manifest[lang] = items
    nf = sum(groups[s].g.iloc[0] == "female" for s in chosen); nm = sum(groups[s].g.iloc[0] == "male" for s in chosen)
    print(f"{lang}: {len(chosen)} speakers ({nf} F / {nm} M), {len(items)} items")
    if len(chosen) < N_SPEAKERS: print("  WARNING: fewer speakers than wanted; raise N_CANDIDATES and re-run from step 3")
"""),
md("## 7. Save locally and upload to a private Hugging Face dataset"),
code(r"""
import shutil
OUT = "/content/unseen_speaker_testset"
shutil.rmtree(OUT, ignore_errors=True)
for lang, items in manifest.items():
    for it in items:
        src_ref = os.path.join(WORK, lang, "wav", it["ref_cv_path"].replace(".mp3", ".wav"))
        src_tg = os.path.join(WORK, lang, "wav", it["target_cv_path"].replace(".mp3", ".wav"))
        for src, dst in [(src_ref, it["ref_audio"]), (src_tg, it["target_audio"])]:
            os.makedirs(os.path.dirname(os.path.join(OUT, dst)), exist_ok=True)
            shutil.copy(src, os.path.join(OUT, dst))
    with open(os.path.join(OUT, f"{lang}.jsonl"), "w", encoding="utf-8") as f:
        for it in items: f.write(json.dumps(it, ensure_ascii=False) + "\n")

with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
    f.write(f'''---
license: cc0-1.0
language: [fa, ckb]
---
# Unseen-speaker TTS test set (Persian, Central Kurdish)

Built from the **{' + '.join(SPLITS)}** splits of Mozilla Common Voice 17.0 (CC0) for evaluating zero-shot TTS on speakers not seen in training.
Per language: {N_SPEAKERS} speakers, 1 reference clip + {N_TARGETS} target clips each ({N_SPEAKERS*N_TARGETS} items).
Filters: up_votes >= 2, down_votes = 0, {MIN_WORDS}-{MAX_WORDS} words, {MIN_SEC}-{MAX_SEC} s; seed {SEED}; manual rejection of noisy references: {REJECT}.
Audio: mono 24 kHz WAV. Speaker IDs are anonymous; Common Voice client IDs are not included.
Files: `fa.jsonl`, `ckb.jsonl` (id, speaker, gender, ref_audio, ref_text, target_audio, target_text, original Common Voice file names, durations).
''')

api.create_repo(OUT_REPO, repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(folder_path=OUT, repo_id=OUT_REPO, repo_type="dataset", commit_message="Unseen-speaker test set from Common Voice 17.0 test + dev splits")
shutil.make_archive("/content/unseen_speaker_testset", "zip", OUT)
print("Uploaded to", OUT_REPO, "and saved /content/unseen_speaker_testset.zip")
"""),
md("## 8. Quick check"),
code(r"""
for lang, items in manifest.items():
    d = pd.DataFrame(items)
    print(f"\n== {lang}: {d.speaker.nunique()} speakers, {len(d)} items, genders: {d.groupby('speaker').gender.first().value_counts().to_dict()}")
    print(f"   ref {d.ref_dur.mean():.1f}s avg, target {d.target_dur.mean():.1f}s avg, target words {d.target_text.str.split().str.len().mean():.1f} avg")
    print("   example:", d.iloc[0].target_text)
"""),
]
NOTEBOOK = "eval/Build_Unseen_Speaker_Testset.ipynb"
METADATA = {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}, "colab": {"provenance": []}}


def render():
    nb = {"cells": cells, "metadata": METADATA, "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    from pathlib import Path
    out = Path(__file__).resolve().parents[2] / "notebooks" / NOTEBOOK
    out.write_text(render(), encoding="utf-8")
    print("wrote", out)
