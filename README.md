<div align="center">

# lm-kit

<!-- visual:start -->
<p align="center">
  <img src="assets/readme/card.svg" alt="lm-kit: Small, schema-locked language models for the fleet - harvest the corpus, train a tiny transformer, export int8, ship it beside the app. Standard library only, no network, no key." width="100%">
</p>
<!-- visual:end -->

![Licence](https://img.shields.io/badge/licence-PolyForm%20Noncommercial%201.0.0-2e7d32)
![Python](https://img.shields.io/badge/python-3.8%2B-3776ab)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Network](https://img.shields.io/badge/network-not%20required-brightgreen)
![Status](https://img.shields.io/badge/status-pipeline%20built%2C%20models%20not%20trained-orange)

**Small, schema-locked language models for the drsamonline fleet.**

Harvest the corpus from the repositories · train a tiny transformer · export int8 · ship it
beside the app. One file per stage, standard library only, no network, no API key.

</div>

---

## The boundary

This kit builds models that turn a sentence into **the JSON an app already knows how to use**.
It does not build chat. A model here is a function with weights: text in, a schema-valid object
out, and a refusal when the request does not fit.

Nothing here is a diagnostic or a clinical engine. Several apps that will use these models are
clinical, and mapping case text to rubric identifiers is a retrieval aid: not a clinical judgement,
and never to be presented as one.

The fleet already has both ends. `ml-kit` is light AI, classic algorithms with no model. The user's
own key through `sui` or `ai-bridge` is heavy AI. This is the middle.

## Status

| | |
|---|---|
| Analysis | **complete** — 157 repositories, 73,426 files, 2,042,289 lines |
| Model family | **decided** — eight core models, one shared base with low-rank deltas |
| Corpus harvester | **working** — 505,017 pairs across eleven models, deterministic |
| Tokenizer | **working** — 4,096-token BPE, 3.29 characters per token |
| Trainer | **working** — byte and BPE, masked loss, LoRA, resume, int8 export, model card |
| Evaluator | **working** — scores the task, carries intervals, fails a gate |
| Kernel | **working** — C and WebAssembly, verified against PyTorch, applies adapters |
| Demo model | **1.08 M params** — valid JSON every time, a third of fields right |
| Production models | **not trained** — 3–15 GPU-hours per run on one T4 (see the dossier) |

## Quickstart

The first command needs the source repositories checked out beside this one. If you just want to
see the pipeline run, skip to the sample below — it needs nothing but this repository.

```bash
# 1. harvest — point it at a directory holding the repo checkouts
python3 tools/lm-corpus-harvest.py --root ../src --out ../corpus

# 2. tokenizer
python3 tools/lm-bpe.py train --corpus ../corpus --models act --vocab 4096 --bpe bpe-act.json
python3 tools/lm-bpe.py stats --bpe bpe-act.json --corpus ../corpus --model act

# 3. train (CPU is enough to prove the pipeline; a GPU is needed to ship)
python3 tools/lm-train.py --corpus ../corpus --model act --out ../run \
        --tokenizer bpe --bpe bpe-act.json --steps 180 --batch 4
#    --device auto takes a GPU when torch sees one; --amp adds fp16 autocast on CUDA

# 4. sample
python3 tools/lm-train.py --run ../run --generate "Job postings from 185 sources"

# 5. score it — the metric is on the output, not the loss
python3 tools/lm-eval.py --run ../run --corpus ../corpus --model act \
        --gate json_valid=0.90 --gate field_match=0.70
```

### Without the checkouts

Sixty real pairs ship in `docs/sample/`, so the pipeline can be run from a clean clone:

```bash
python3 tools/lm-bpe.py train --corpus docs/sample --models act --vocab 1024 --bpe /tmp/bpe.json
python3 tools/lm-train.py --corpus docs/sample --model act --out /tmp/run \
        --tokenizer bpe --bpe /tmp/bpe.json --steps 120 --batch 2
python3 tools/lm-eval.py --run /tmp/run --corpus docs/sample --model act --limit 10
```

## Training on a GPU

`--device auto` takes a GPU when torch sees one. On Kaggle's free tier that is a T4 x2 with a
30-hour weekly quota, and one epoch of `rep` is minutes, not days.

```bash
python3 tools/lm-train.py --corpus ../corpus --model rep --out ../run-rep \
        --tokenizer bpe --bpe bpe-rep.json --steps 4718 --batch 16 \
        --ckpt-every 1000 --device auto
```

`docs/KAGGLE.md` has the quotas, the session limits and the resume procedure;
`notebooks/lm-kit-kaggle.ipynb` is the whole pipeline as a notebook you upload and run.

## What it produced

```
rep       359432 pairs  rubric text → id, book, section, graded remedies
verse     133309 pairs  word → ARPAbet pronunciation, from the CMU dictionary
book        5502 pairs  prose → book, author, section
act         2626 pairs  description → tool or API, with constraints
materia     1709 pairs  proving paragraph → remedy
skill       1610 pairs  capability in prose → skill id, category, tags
tutor        392 pairs  question + options → key and rationale
std          246 pairs  document request → NABH or AYUSH standard, chapter, elements
forge         98 pairs  capability or pitch → KILN spec
file          72 pairs  description → the file tool that does it
audit         21 pairs  lesson or issue → guard, severity, status
```

The repertory corpus is the one that matters. Its 359,432 pairs stream to 305,920 blocks: 78 M
tokens in 157 MB, loaded in 33 seconds. The trainer holds it without materialising every block.

Two runs of the same checkouts produce byte-identical files and identical SHA-256s. The
licence gate skipped one book — Bach's *Free Thyself* (1932), which enters the US public
domain on 1 January 2028 — and recorded why.

## The demo run, honestly

Same corpus, same shape, same 180 steps, same CPU. Only the tokenizer changes.

| | byte-level | BPE 4,096 |
|---|---|---|
| chars per token | 1.00 | 3.29 |
| parameters | 1,083,520 | 1,514,240 |
| eval loss per token | 1.0083 | 3.2267 |
| **bits per character** | 1.4547 | **1.4149** |

Read the per-token row and BPE looks three times worse. Divide by characters per token and it is
2.7% better. The generated text settles it: the byte model produces `"cat": "Bungorincdinaly"` and
the BPE model produces `"cat": "Games & Comics"`. The format is learned; the vocabulary is not.
That is the right result for 1.5 M parameters and three CPU minutes, and it is what the 22 M model
and a few GPU-hours closes.

## The kernel

`kernel/lm.c` runs the model without Python. One architecture, one file, libc and libm only.

```bash
python3 tools/lm-export-c.py --run ../run-act --out ../run-act/model.lmk
cd kernel && make && ./lm ../run-act/model.lmk "Job postings from 185 sources"
```

It loads the `.lmk` that `lm-export-c.py` writes, dequantises the int8 weights once, and runs
the same forward pass the trainer ran: RMSNorm, RoPE, causal attention with a KV cache, SwiGLU,
tied output. 47 KB of binary for a 1.08 M-parameter model.

Both tokenizers are verified against PyTorch. `kernel/parity.py` generates greedily on each side
and compares the strings: three prompts match exactly on the byte model, three on the BPE model,
against fp32 exports. An int8 export diverges after about thirteen tokens, which is the quantiser
rather than the kernel, and is why the parity test runs fp32.

The BPE merges travel inside the `.lmk`, so the kernel tokenises as the trainer did: whitespace
split words, lowest-rank pair merged repeatedly, a space between words. The ranks live in a hash
table and the byte expansions are built once at load.

| | byte model | BPE model |
|---|---|---|
| throughput, 1.08 M / 1.51 M params, one core | 319 tok/s | **533 tok/s** |
| binary | 56 KB | 56 KB |

It also builds to WebAssembly. `make lm.wasm` produces a 44 KB module that runs the same model
under WASI and returns byte-identical output.

| | size | throughput |
|---|---|---|
| native, `-O2` | 56 KB | 319 tok/s |
| wasm32-wasi, `-Os` | **44 KB** | 82 tok/s |

Size depends entirely on the flags. The default build carries 1.1 MB of debug info; `-Os` gives
44 KB. In a browser that module still needs a WASI shim, though under Node's WASI it runs as it is.

BPE is faster per token and covers more text per token, so 200 of its tokens is roughly 600
byte-tokens of output.

These rates were first published as 527, 1,016 and 157 tok/s. Those were wrong: the benchmark
divided a fixed 200 by the elapsed time of a run that emitted about 110 tokens and stopped at
EOS. Dividing by what was actually generated gives the figures above.

The inner loop is float arithmetic on dequantised weights, because the first job was to match
PyTorch. An integer dot product is the next change, and it gets measured against a properly tuned
baseline rather than a default one.

## The family

| Model | Job | Params | Q4 |
|---|---|---|---|
| lm-book | read a book, return its structure | 24 M | 13 MB |
| lm-materia | a proving, as structured remedy knowledge | 30 M | 16 MB |
| lm-rep | case text → rubric IDs, never a remedy | 48 M | 26 MB |
| lm-act | one sentence → one command | 15 M | 8 MB |
| lm-tutor | question, answer, rationale | 34 M | 18 MB |
| lm-forge | idea → spec, or spec → patch | 60 M | 33 MB |
| lm-audit | diff or log → findings and a verdict | 24 M | 13 MB |
| lm-fleet | route and compose across the seven | 90 M | 48 MB |

Eight group models share one 3 M base plus a small delta each — nine specialities for about 4 MB.

## Repository layout

```
tools/     the four stages — harvest, tokenize, train, evaluate
kernel/    the C inference kernel and its parity test
docs/      the dossier and the five proposals that led to it
models/    the corpus manifest and the two demo checkpoints with their cards
tests/     a smoke test that runs without the repositories or the network
```

## Documentation

| | |
|---|---|
| [`docs/DOSSIER.md`](docs/DOSSIER.md) | the whole project in one file — analysis, family, measurements, mistakes |
| [`docs/API.md`](docs/API.md) | every option and function, generated from the source by `tools/gen-api.py` |
| [`docs/AUDIT.md`](docs/AUDIT.md) | the nine findings from the release-gate review, and what was fixed |
| [`docs/EVAL.md`](docs/EVAL.md) | the measured numbers, with intervals, and why the BPE model fails |

Start with [`docs/DOSSIER.md`](docs/DOSSIER.md). It covers the whole arc: how the fleet was read,
what it contains, which models are worth building, what the corpora measure, what was built and run,
what the external research changed, and what is left.

The `.docx` files in `docs/` are the same material formatted for circulation, and the five earlier
proposals are kept as the detailed per-topic versions.

## Licence

PolyForm Noncommercial 1.0.0 — free for personal use, commercial use requires a licence.

---

## Support

**Sponsor:** [GitHub Sponsors](https://github.com/sponsors/drsamonline) · [Ko-fi](https://ko-fi.com/matneo) · [PayPal](https://paypal.me/drsohilmomin?locale.x=en_GB&country.x=IN) · [books](https://www.amazon.com/stores/author/B08ZT331LY/allbooks) · UPI `drsohilboi@ybl` — free, offline, no account

Nothing is gated behind it: no accounts, no tracking.

## Tests

`node test-node.js` runs the smoke suite and prints the total, which is the number this section states:

```
29 passed, 0 failed, 1 skipped
```