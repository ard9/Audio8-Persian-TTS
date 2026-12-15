# Audio8-Persian-TTS 🎙️

**Persian (Farsi) fine-tuning of [Audio8 TTS](https://github.com/Edge0-AI/Audio8_TTS)** — a 0.6B-parameter multilingual text-to-speech model with zero-shot voice cloning that does **not** officially support Persian.

To our knowledge (checked October 2026), this is the **first public Persian adaptation of Audio8 TTS**, and it was trained on free or low-cost Google Colab hardware. The repository also contains the **Central Kurdish (Sorani)** adaptation; both are described in our paper: [doi.org/10.20944/preprints202612.0891.v1](https://doi.org/10.20944/preprints202612.0891.v1) (see [Citation](#-citation)).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ard9/Audio8-Persian-TTS/blob/main/notebooks/Audio8_Persian_Finetune.ipynb)
[![Model on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Audio8--TTS--Persian-yellow)](https://huggingface.co/ArminRahimi/Audio8-TTS-Persian)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Tests](https://github.com/ard9/Audio8-Persian-TTS/actions/workflows/tests.yml/badge.svg)](https://github.com/ard9/Audio8-Persian-TTS/actions/workflows/tests.yml)

[فارسی](README_fa.md)

---

## 🔊 Samples

The fine-tuned and voice-clone samples come from the v0.2 run (step 7000, the published model). None are cherry-picked: each is the single fixed-seed sample generated automatically after the checkpoint was saved.

| Text | Base model (before) | Fine-tuned (step 7000) | Voice clone (step 7000) |
|---|---|---|---|
| سلام، امروز هوا خیلی خوب است و می‌خواهم کمی در پارک قدم بزنم. | [base_s01.wav](samples/base_s01.wav) | [ft_s01.wav](samples/ft_s01.wav) | [clone_s01.wav](samples/clone_s01.wav) |
| این یک آزمایش برای سنجش کیفیت مدل تبدیل متن به گفتار فارسی است. | [base_s02.wav](samples/base_s02.wav) | [ft_s02.wav](samples/ft_s02.wav) | — |
| دیروز با دوستام رفتیم سینما، فیلمش واقعاً عالی بود! | — | [ft_s03.wav](samples/ft_s03.wav) | — |

**Earlier v0.1 run** (10 Mana-TTS parts, sentence 1 at each checkpoint): [step 300](samples/progress_step0300.wav) · [step 600](samples/progress_step0600.wav) · [step 900](samples/progress_step0900.wav) · [step 1200](samples/progress_step1200.wav)

The voice-clone sample uses a reference clip from GPTInformal-Persian (a second speaker). Per-checkpoint logs: [v0.2](docs/training_samples_index.jsonl) · [v0.1](docs/training_samples_index_v0.1.jsonl).

## 📊 Results (v0.2)

| | Value |
|---|---|
| Training data | Mana-TTS + GPTInformal-Persian: **≈ 77 h of audio** (≈ 55.5k utterances) after filtering (only HIGH-alignment clips of 1–20 s kept) |
| Training steps / epochs | 7000 optimizer steps / 2 epochs (effective batch 16) |
| Hardware | 1× T4 on Google Colab (fp16 autocast), over several sessions resumed from Hub checkpoints |
| Eval loss (slow + fast AR, held-out) | **8.005** at step 7000; best 7.983 at step 6000 (v0.1: 8.80, different eval split). |
| Generation | All test sentences reached end-of-speech at step 7000 (no run-on or truncated outputs) |
| Listening impression | Intelligible Persian speech; prosody is still somewhat robotic. |
| CER (Whisper ASR on generated speech) | not measured yet |
| MOS, naturalness (10 listeners, 20 unseen sentences, blind) | **3.32 ± 0.12** (original recordings: 4.79 ± 0.06) |


## ✨ What's in this repo

| Path | What it is |
|---|---|
| [`notebooks/Audio8_Persian_Finetune.ipynb`](notebooks/Audio8_Persian_Finetune.ipynb) | One-click Colab notebook: data preparation, training, per-checkpoint audio samples, testing, export and upload to Hugging Face. |
| [`notebooks/Audio8_Kurdish_Sorani_Finetune.ipynb`](notebooks/Audio8_Kurdish_Sorani_Finetune.ipynb) | The same notebook for Central Kurdish (Sorani); see [below](#-central-kurdish-sorani). |
| [`notebooks/v3/`](notebooks/v3) | Experiment v3: six runs (Persian, Kurdish, Kurdish from Persian, each with/without a language tag, and a joint model), all with Common Voice added. See [docs/EXPERIMENT_V3.md](docs/EXPERIMENT_V3.md). |
| [`notebooks/eval/`](notebooks/eval) | Unseen-speaker test set (Common Voice) and evaluation: CER/WER, speaker similarity and a voice-cloning diagnosis for every model. |
| [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) | Research log: what was done, results, decisions and open items. |
| [`src/fa_tools.py`](src/fa_tools.py) | All the logic the notebook uses (embedded into it with `%%writefile`). |
| [`scripts/synthesize.py`](scripts/synthesize.py) | Command-line inference from an exported model, a Hugging Face ID, or a raw checkpoint. |
| [`scripts/upload_to_hf.py`](scripts/upload_to_hf.py) | Publishes an exported model and its model card to the Hugging Face Hub. |
| [`scripts/build_notebook.py`](scripts/build_notebook.py) | Rebuilds both notebooks from `src/fa_tools.py`. |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) · [`docs/MODEL_CARD_ckb.md`](docs/MODEL_CARD_ckb.md) | Hugging Face model cards (Persian, Central Kurdish). |
| [`docs/PUBLISHING.md`](docs/PUBLISHING.md) | Step-by-step checklist for GitHub and Hugging Face releases. |
| [`tests/`](tests) | CPU end-to-end test of the whole pipeline with a tiny stand-in model. |

## 🚀 Quick start (Colab)

1. Click **Open in Colab** above.
2. **Runtime → Change runtime type → GPU.** An L4 or A100 (Colab Pro) is recommended; the free T4 works but is slower.
3. Create a Hugging Face **write** token and add it to Colab's 🔑 Secrets panel as `HF_TOKEN`.
4. Review the settings cell (set `HF_USERNAME`), then **Runtime → Run all**.
5. If the session ends, run **Run all** again — on the same or another machine (Colab or Kaggle). Training resumes from the last checkpoint stored on the Hub.

Default settings train on all 77 parts of Mana-TTS (≈ 114 h). Use `MANA_PARTS = 10` (≈ 15 h) for a quick test.

## 🟢 Central Kurdish (Sorani)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ard9/Audio8-Persian-TTS/blob/main/notebooks/Audio8_Kurdish_Sorani_Finetune.ipynb)

The same pipeline, for Central Kurdish, trained on [central-kurdish-tts4all](https://huggingface.co/datasets/aranemini/central-kurdish-tts4all) (≈ 35 h of read speech, 3 speakers, 24 kHz).

- **Starting point:** `INIT_MODEL = "base"` (default) starts from the original Audio8; `"persian"` starts from [Audio8-TTS-Persian](https://huggingface.co/ArminRahimi/Audio8-TTS-Persian). Use a different `RUN_NAME` for each. In our matched 3-epoch runs, starting from Audio8 was better: MOS **3.14 ± 0.10** vs. 2.78 ± 0.10 (original recordings 4.71; 10 native listeners, 30 unseen sentences) and held-out loss 7.906 vs. 7.953. Starting from Persian also produced a Persian accent in early checkpoints.
- **Released models:** [ArminRahimi/Audio8-TTS-Kurdish-Sorani](https://huggingface.co/ArminRahimi/Audio8-TTS-Kurdish-Sorani): branch `main` = from Audio8 (recommended), branch `from-persian` = from the Persian model. Both are the final checkpoint (3 epochs, 3,261 steps, 1× T4).
- **Text:** `normalize_ckb()` keeps the Sorani letters (ە ڕ ڵ ۆ ێ ڤ), unifies Arabic letter variants and spells numbers out in Kurdish (`١٤٠٢` → «هەزار و چوار سەد و دوو»).
- **Voices:** the speaker with the most audio is the default voice (no reference clip); the other two are always trained with a same-speaker reference, so the model learns voice cloning without mixing voices.
- **⚠️ Non-commercial:** the dataset is CC BY-NC-ND 4.0. The notebook keeps the prepared data in a **private** repo, and the model card ([`docs/MODEL_CARD_ckb.md`](docs/MODEL_CARD_ckb.md)) releases the weights under **CC BY-NC 4.0** (research, education and non-commercial use only).

Other Central Kurdish TTS data: [SoraniTTS](https://data.mendeley.com/datasets/jmtn248cc9/5) (≈ 19 h, one speaker, CC BY 4.0) would allow a commercially usable model, but it is not on the Hugging Face Hub.

### Storage

Everything is stored on the Hugging Face Hub; local disk is only a cache.

| What | Where | Visibility |
|---|---|---|
| Prepared codec data | dataset repo `<user>/audio8-fa-codes` | public (Mana-TTS and GPTInformal are CC0) |
| Checkpoints, samples, manifests | model repo `<user>/audio8-fa-training` (newest checkpoint only, history squashed) | private |
| Final exported model | model repo `<user>/Audio8-TTS-Persian` | public |

Nothing depends on one machine: any notebook with the token downloads the prepared data in seconds and resumes the run.

## 🔧 How it works

```
Mana-TTS / GPTInformal parquet  ──►  44.1 kHz audio  ──►  Audio8 codec codes (10 × T)
            (downloaded once)                               one .tar per part on the Hugging Face Hub
                                                                       │
                     train/eval manifests (some rows with a same-speaker reference clip)
                                                                       │
  fine-tune both DualAR branches ──► checkpoint (Hub) ──► auto-generate test sentences ──► listen
                                                                       │
                                     export standalone bf16 model ──► Hugging Face Hub
```

- **Data is prepared once.** Each dataset part is downloaded, encoded to codec codes and stored as one `.tar` on the Hub; codes for all 114 h of Mana-TTS take < 300 MB. Later sessions, on any machine, download them in seconds.
- **Persian voice cloning.** Mana-TTS rows are trained mostly without a reference (so the default voice is Mana's speaker). GPTInformal rows always use a reference clip of the same speaker, teaching the model to clone voices in Persian.
- **Robust on Colab.** Incomplete checkpoints from a disconnect are detected and skipped. Each checkpoint is backed up to a private Hub repo where only the newest is kept (history squashed so storage does not grow).

### Fixes to the upstream SFT pipeline

The stock `audio8_tts_sft.sh` (repo commit `07e40f5`) does not run as-is on a single Colab GPU. This project trains through the upstream dataset, loss and trainer classes, with these changes:

| Upstream behavior | Change here |
|---|---|
| Passes `--deepspeed configs/deepspeed_zero2.json`, but that file is not in the repo. | No DeepSpeed (unnecessary on one GPU). |
| Enables `--gradient_checkpointing`, but `ArkttsModel` does not implement Transformers' checkpointing API, so `Trainer` raises an error. | Activation checkpointing implemented directly on the slow-AR layers. |
| `forward(**kwargs)` makes `Trainer` assume the loss is already normalized for gradient accumulation; the repo's loss is a plain mean, so gradients are scaled by the accumulation factor. | `trainer.model_accepts_loss_kwargs = False`. |
| Loads and trains weights in pure bf16, where small learning-rate updates are rounded away. | fp32 master weights + bf16/fp16 autocast, 8-bit AdamW. |
| Evaluation gathers full 155k-vocabulary logits. | `prediction_loss_only=True`. |

### Text normalization

`fa_tools.normalize_fa()` is applied identically at training and inference time: Arabic → Persian letters (ي→ی, ك→ک), Persian/Arabic digits → spoken words (`۱۴۰۲` → «هزار و چهارصد و دو»), percent, decimals, thousands separators, diacritics removal, and whitespace/punctuation cleanup. Zero-width non-joiners are removed because the upstream `clean_text()` strips them anyway.

## 💻 Local inference

```bash
git clone https://github.com/ard9/Audio8-Persian-TTS.git && cd Audio8-Persian-TTS
pip install -r requirements.txt   # plus a CUDA build of PyTorch for GPU inference
python scripts/synthesize.py --model ArminRahimi/Audio8-TTS-Persian --text "سلام! حال شما چطور است؟" --output hello.wav

# voice cloning (5–10 s clean clip + its exact transcript)
python scripts/synthesize.py --model ArminRahimi/Audio8-TTS-Persian --text "سلام" \
    --reference-audio me.wav --reference-text "متن دقیق صدای مرجع" --output clone.wav
```

## ⚠️ Limitations

- **Training data:** v0.2 uses ≈ 77 h after filtering (Mana-TTS + GPTInformal). Mana-TTS is essentially **one speaker**, and GPTInformal adds a second. Prosody and voice variety are limited (prosody still sounds somewhat robotic), and cloning of unseen voices is weaker than in Audio8's officially supported languages.
- **Compute:** a single Colab T4 (7000 steps, 2 epochs). Longer schedules and hyperparameter search were not possible within this budget.
- **No phonemizer (G2P):** Persian script omits short vowels, so the model infers pronunciation from data. Homographs (e.g. کُرد / کَرد), the ezafe (-e) and rare words can be mispronounced.
- **Text coverage:** numbers are expanded to words, but dates, abbreviations, Latin-script words and code-switching are not handled specially.
- **Base model:** Audio8 TTS is a *Preview* checkpoint; Persian was never part of its pre-training.
- **Evaluation:** a small MOS test (10 listeners, 20–30 sentences per system); no ASR-based intelligibility (CER) measurement yet.
- Inputs longer than ~150 characters are split into sentences and synthesized separately.

## 🛡️ Responsible use

This model can imitate voices. Only clone a voice with the speaker's explicit consent, and clearly disclose synthetic audio. Do not use it for impersonation, fraud or misinformation. The Mana-TTS and GPTInformal authors explicitly prohibit using their data to imitate the speakers' voices for malicious purposes.

## 🗺️ Roadmap

- [ ] Automatic intelligibility (CER with a Persian Whisper model) and speaker-similarity evaluation per checkpoint
- [x] Human MOS evaluation (Persian and Central Kurdish)
- [ ] Data-size ablation (15 h vs. 50 h vs. 114 h)
- [ ] Multi-speaker training (e.g. [ParsVoice](https://arxiv.org/abs/2510.10774))
- [ ] Persian G2P / ezafe handling
- [ ] Hugging Face Space demo

## 🙏 Acknowledgements & references

- **Audio8 TTS** — base model, codec and SFT code (Apache-2.0): [GitHub](https://github.com/Edge0-AI/Audio8_TTS) · [Hugging Face](https://huggingface.co/Audio8/Audio8-TTS-Preview-0.6b)
- **Fish Audio S2 Pro / Fish Speech** — the DualAR architecture Audio8 builds on: [GitHub](https://github.com/fishaudio/fish-speech)
- **Mana-TTS** — 114 h single-speaker Persian corpus (CC0), from the *Nasl-e-Mana* magazine of Iran's blind community: [dataset](https://huggingface.co/datasets/MahtaFetrat/Mana-TTS) · [paper](https://aclanthology.org/2025.naacl-long.464/)
- **GPTInformal-Persian** — 6 h informal Persian speech (CC0): [dataset](https://huggingface.co/datasets/MahtaFetrat/GPTInformal-Persian)
- **central-kurdish-tts4all** — ≈ 35 h Central Kurdish speech, 3 speakers (CC BY-NC-ND 4.0): [dataset](https://huggingface.co/datasets/aranemini/central-kurdish-tts4all)
- **Hugging Face Transformers**, **bitsandbytes**, **num2fawords**

Related Persian TTS work: [ParsVoice](https://arxiv.org/abs/2510.10774), [Persian Tacotron2 on ManaTTS](https://huggingface.co/MahtaFetrat/Persian-Tacotron2-on-ManaTTS), [ParsVoice-XTTS](https://huggingface.co/MohammadJRanjbar/ParsVoice-XTTS), [Chatterbox-TTS-Persian](https://huggingface.co/Thomcles/Chatterbox-TTS-Persian-Farsi), [Persian-tts-coqui](https://github.com/karim23657/Persian-tts-coqui).

## 📝 Citation

If you use this work, please cite the paper, together with Audio8 TTS and the datasets:

```bibtex
@misc{rahimi2026audio8,
  title  = {Teaching a Compact Codec Language Model New Languages on a Single Free GPU: Persian and Central Kurdish Adaptations of Audio8 TTS},
  author    = {Rahimi Darehbagh, Armin and Yari, Tannaz},
  year      = {2026},
  publisher = {Preprints.org},
  doi       = {10.20944/preprints202612.0891.v1},
  url       = {https://doi.org/10.20944/preprints202612.0891.v1}
}

@misc{audio8_persian_tts_2026,
  title        = {Audio8-Persian-TTS: Adapting a Compact Multilingual TTS Model to Persian},
  author       = {Rahimi Darehbagh, Armin},
  year         = {2026},
  howpublished = {\url{https://github.com/ard9/Audio8-Persian-TTS}}
}

@misc{audio8_tts,
  title        = {Audio8 TTS Preview: SOTA-Class TTS at Compact Scale},
  author       = {{Audio8 / Edge0-AI}},
  year         = {2026},
  howpublished = {\url{https://github.com/Edge0-AI/Audio8_TTS}}
}

@inproceedings{qharabagh-etal-2025-manatts,
  title     = {{M}ana{TTS} {P}ersian: A Recipe for Creating {TTS} Datasets for Lower-Resource Languages},
  author    = {Qharabagh, Mahta Fetrat and Dehghanian, Zahra and Rabiee, Hamid R.},
  booktitle = {Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)},
  year      = {2025},
  address   = {Albuquerque, New Mexico},
  publisher = {Association for Computational Linguistics},
  pages     = {9177--9206},
  url       = {https://aclanthology.org/2025.naacl-long.464/}
}
```

## 📄 License

Code in this repository: [Apache License 2.0](LICENSE). The fine-tuned weights are a derivative of Audio8 TTS (Apache-2.0); see [NOTICE](NOTICE). Training data: Mana-TTS and GPTInformal-Persian (CC0-1.0).

The Central Kurdish model is trained on central-kurdish-tts4all (CC BY-NC-ND 4.0) and is released for **non-commercial use only** (CC BY-NC 4.0).
