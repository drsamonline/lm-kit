# Training on Kaggle

Kaggle's free GPU is the cheapest way to get a production run out of this kit. This page is the
operating manual: what the free tier gives you, what to change in the code (nothing), and what to
expect at each stage.

The notebook is `notebooks/lm-kit-kaggle.ipynb`. Upload it to Kaggle, set the accelerator, run it
top to bottom.

## What the free tier is

| | |
|---|---|
| GPU | 2 × NVIDIA T4, 16 GB each |
| Quota | ~30 GPU-hours a week, one shared pool, resets Saturday 00:00 UTC (05:30 IST) |
| Session | 12 hours max, 20 minutes idle |
| RAM | 29 GB |
| Disk | 20 GB persisted in `/kaggle/working` |
| Gate | a verified phone number before GPUs and internet are enabled |

One hour on T4 x2 costs one quota hour, not two, even though there are two cards. A model this size
cannot use both — leave it on one.

The P100 was retired on 15 September 2026, so T4 x2 is the only free GPU option.

## What to change in the code

Nothing. `--device auto` picks up the GPU when torch sees one and falls back to CPU when it does not.
Before that flag existed the trainer built CPU tensors only, so a rented GPU sat idle next to a
working training loop.

Three flags matter on Kaggle:

| Flag | Why |
|---|---|
| `--device auto` | takes the T4 when it is there |
| `--ckpt-every 1000` | writes `model.pt` and `ckpt.json` mid-run, so a killed session costs the last checkpoint and not the run |
| `--resume` | continues from that checkpoint instead of starting over |

`--amp` turns on fp16 autocast, which is roughly 4× faster on a T4 (65 TFLOPS against 8 in fp32).
It is off by default: the scaled-gradient path has not been exercised on CUDA in this repository, so
the first run should be fp32, and `--amp` added once that run is clean.

## The run, stage by stage

Measured on a 4-core CPU pod while building this page, so the wall-clock is a floor for what Kaggle
will do, not a ceiling:

| Stage | Command | What it costs |
|---|---|---|
| clone | `git clone --depth 1` × 6 repos | ~250 MB, under a minute |
| harvest | `lm-corpus-harvest.py --models rep` | 359,432 pairs, ~40 s, deterministic |
| tokenizer | `lm-bpe.py train --vocab 4096` | 2 min 8 s, 45 KB of merges |
| count steps | `lm-train.py --steps 1` | 62 s to stream 39 MB |
| train | `lm-train.py --steps 4718` | one epoch; see the dossier for GPU hours |
| eval | `lm-eval.py --gate json_valid=0.90` | seconds per 200 held-out pairs |
| export | `lm-export-c.py` | seconds, writes `model.lmk` |

The corpus, at the 4,096-token BPE: 75,496 train blocks of 256 tokens (19.3 M tokens), 1,534 eval
blocks, 4,718 steps per epoch at batch 16.

The dossier prices one epoch of a 22 M model at 9–18 minutes on a T4. A 12-hour session is 40–80
epochs; the weekly quota is far more than this model can use well.

## Persistence and resume

`/kaggle/working` survives a session only if you save a version with its output:
**Save Version → Save & Run All**. Quick Save keeps the code and throws the weights away.

With that done, a dead session costs one checkpoint interval:

```bash
python3 tools/lm-train.py ... --ckpt-every 1000 --resume
```

`ckpt.json` carries the total step count, so a resumed run reports the steps the model has seen
rather than the steps of the last session.

## Private repositories

`corpus-extendum` (79 book pairs) and `forge` (17 audit pairs) are private. Add a GitHub fine-grained
token as a Kaggle secret named `GITHUB_TOKEN` (Add-ons → Secrets); the clone cell uses it when it is
there and skips those repos when it is not. The public repos are enough for `rep`, which is the model
worth training first.

## Set the notebook private

A Kaggle notebook is public by default, and this one clones your corpus and writes model weights into
its output. Set **Visibility → Private** before the first run.

## Why a new repository does not change a model

The corpus does not read the fleet. It reads eleven named repositories, and one specific file inside
each. Adding a repository — even a good one — changes nothing until an extractor exists that knows
what to take from it.

| Repository | Feeds | What is read |
|---|---|---|
| `homoeopathic-materia-medica-repertory-json` | `rep`, `book`, `materia` | 359,432 pairs, the bulk of the corpus |
| `app-poets-studio` | `verse` | `docs/play/dict.js`, 133,309 pairs |
| `TOOLWORKS` | `act`, `file` | `data/catalogue.json` |
| `app-endpoints` | `act` | `data/apis.json` |
| `pico` | `act` | 56 pairs |
| `corpus-extendum` | `book` | `data/catalog.json` |
| `KILN` | `forge` | `catalogue/` and `specs/` |
| `knowledge` | `audit` | `index.json` |
| `forge` | `audit` | `LEARNINGS.md` |
| `ntet-homoeopathy-cbt` | `tutor` | `data/` |
| `Samhati` | `skill` | `samhati/data/index.json`, 1,610 skills |
| `abhilekh` | `std` | `docs/play/packs/*.pack.js`, 246 templates |

Everything else in the fleet is context, not training data. That is deliberate: the harvester takes
real records with their provenance, and never paraphrases, so a file it does not understand is a
file it does not read.

So the question "are the models training on the latest repositories" has two different answers.

**Is the corpus current with its sources?** Check it, do not assume:

```bash
python3 tools/corpus-drift.py --root ../src
```

On 10 December 2026, with all eleven sources freshly cloned, nine of eleven models came back
byte-identical and `audit` had moved 20 → 21 pairs, because `forge` and `knowledge` had changed.
Pushing to a repository is not the same as changing the data a model reads.

**Should the new repositories feed a model?** That is a new extractor, not a re-run. The December
cohort — about 55 repositories — is mostly apps, games, browsers and tooling, and of the seven I
opened their JSON was `package.json`, JSON Schema and app state. Two did hold real data, and both
are now wired in:

- `Samhati/samhati/data/index.json` → the **`skill`** model, 1,610 pairs. A capability written in
  prose in, the skill id, name, category and tags out. It is the shape `act` already learns from,
  for work rather than for tools, and it doubled what `act` had in one file.
- `abhilekh/docs/play/packs/*.pack.js` → the **`std`** model, 246 pairs. A document request in
  (`Policy — Scope of Services and Admission`), and the standard that governs it out: code,
  chapter, category, whether it is Core, and the objective elements it satisfies. Seven packs, NABH
  hospitals 6th edition through to the NCH homoeopathy pack.

The packs are JavaScript, not JSON, because `fetch()` is blocked on `file://`. The harvester
brace-matches the `PACK` literal and never evaluates it.

## Quota discipline

- Turn the accelerator off while editing; turn it on for the training cell.
- Stop the session instead of closing the tab. An idle session keeps burning quota.
- `--amp` and a bigger `--batch` are cheaper than a longer run at fp32.
- Vary `--seed` across runs, not epochs within one. The dossier's pruning result sits inside seed
  noise, and only three seeds showed that.

## What this does not solve

The token budget. 19.3 M BPE tokens against a 22 M model is 0.9 tokens per parameter — a tenth of
what a model wants. Kaggle makes the compute cheap; it does not make the corpus bigger. The two
routes in the dossier's risk table still stand: pretrain on public text, or initialise from
SmolLM2-135 M and distil down.
