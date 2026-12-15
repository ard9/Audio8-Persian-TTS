# Experiment v3: six runs with Common Voice

Why: the v0.2 models ignore the reference voice on unseen speakers (see
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), section 4). Common Voice adds many speakers (157 for Persian after filtering), each always
trained with a same-speaker reference.

Six Colab notebooks in [`notebooks/v3/`](../notebooks/v3), one per run. All runs are trained
from scratch with the same settings (3 epochs, learning rate 3e-5, seed 1234, `MAX_LENGTH`
1024), and all add the Common Voice 17.0 `train` split of their language(s).

| Run | Notebook | Trains | Starts from | Language tag | Training repo |
|---|---|---|---|---|---|
| 1 | `V3_1_Persian_base` | Persian | Audio8 base | — | `audio8-fa-training` |
| 2 | `V3_2_Kurdish_base` | Central Kurdish | Audio8 base | — | `audio8-ckb-training` |
| 3 | `V3_3_Kurdish_from_Persian` | Central Kurdish | final checkpoint of run 1 | — | `audio8-ckb-training` |
| 4 | `V3_4_Persian_tagged` | Persian | Audio8 base | `[fa]` | `audio8-fa-training` |
| 5 | `V3_5_Kurdish_tagged_from_Persian_tagged` | Central Kurdish | final checkpoint of run 4 | `[ckb]` | `audio8-ckb-training` |
| 6 | `V3_6_Joint_Persian_Kurdish_tagged` | Persian + Central Kurdish | Audio8 base | `[fa]` / `[ckb]` | `audio8-ckb-training` |

**Order.** Runs 1, 2, 4 and 6 are independent. Run 3 needs run 1 to be finished, and run 5 needs
run 4. Runs 3 and 5 read the weights of the source run's final checkpoint straight from the
private training repo (no upload step in between) and stop if that run has not reached its last step.

**Questions the runs answer.**
- 1 vs 4 and 2 vs 5: does a language tag change quality?
- 2 vs 3: does starting from Persian help Kurdish (now with Common Voice)?
- 4 + 5 vs 6: two sequential models or one joint model?

## Data

| Language | Sources | Data repo |
|---|---|---|
| Persian | Mana-TTS (77 parts), GPTInformal (5), Common Voice 17.0 `fa` `train` | `audio8-fa-codes` (public; all CC0) |
| Central Kurdish | central-kurdish-tts4all (12 parts), Common Voice 17.0 `ckb` `train` | `audio8-ckb-codes` (**private**; tts4all is CC BY-NC-ND 4.0) |

Parts that are already prepared on the Hub (Mana-TTS, GPTInformal, tts4all from the earlier
runs) are downloaded, not encoded again. The first run of each language encodes its Common Voice data;
the other runs of that language reuse it.

**Common Voice selection** (`cv_fa`, `cv_ckb` in `src/fa_tools.py`):
- only the `train` split; any speaker or sentence that occurs in `dev` or `test` is removed too,
  so the unseen-speaker test set (built from `test` + `dev`) has no overlap with training;
- at least 2 up votes and 0 down votes; 1–20 s; leading/trailing silence trimmed;
- at most 200 clips per speaker (chosen by a hash of the file name); speakers with one clip are dropped;
- speaker IDs are replaced by `cv` + 10 hex characters of a SHA-1 hash;
- every Common Voice speaker is trained with a reference clip of the same speaker and is never a
  default voice, so the model learns voice cloning from many voices without changing its default voice.

## What is the same in every run

- Training settings (the settings cell says to keep them).
- **Evaluation set:** 200 clips per language, chosen by a hash of the clip ID from Mana-TTS/GPTInformal
  (Persian) or tts4all (Kurdish), never from Common Voice. All Persian runs report `eval_loss` on the same
  clips, and so do all Kurdish runs; run 6 has both sets (400 clips).
- Each training clip gets the same reference clip in every run (each clip has its own seeded random generator).
- **Default voice:** the speaker with the most audio per language (Mana-TTS for Persian, the largest
  tts4all speaker for Kurdish).

The joint run has `CKB_REPEAT = 1` by default: every clip is seen as often as in runs 4 and 5.
Set it to 2 to show the Kurdish data twice per epoch.

## Language tags

With `LANG_TAG = True` every training text starts with `[fa] ` or `[ckb] ` (the reference clip's
transcript has no tag). The same must be done when generating: `fa.synthesize(..., lang=..., lang_tag=True)`
adds it. The export writes `audio8_finetune.json` (`{"languages": [...], "lang_tag": true}`), so you can
tell which models need the tag.

## After training

1. Evaluate every run with [`notebooks/eval/Evaluate_Unseen_Speakers.ipynb`](../notebooks/eval/Evaluate_Unseen_Speakers.ipynb)
   (CER/WER, speaker similarity, voice-cloning diagnosis). It reads each run's final checkpoint from the
   training repo, adds the language tag where needed, skips runs that have not finished, and prints a
   table for [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).
2. Run the listening test (MOS + SMOS) with mos-lab.
3. Each notebook uploads its exported model to a **private** repo `audio8-v3-<run>`. Publish only after
   the comparison; Kurdish models are non-commercial (CC BY-NC 4.0).
