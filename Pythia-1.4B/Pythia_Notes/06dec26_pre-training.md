# wake2vec devlog: 2026-12-06, Pythia-1.4B P1 pre-training

> *off to the races*

Pythia-1.4B P1 has not run yet, these are pre-run notes. 

## model choice

Pythia-1.4B and SmolLM2-1.7B are the only near-matched pair in the fourteen-model lineup: 50,304 against 49,152 base vocabulary rows, within 2.3%, and 1.4B against 1.7B parameters, within 1.2x. Holding vocabulary and scale approximately constant
makes **pretraining corpus** the variable. Pythia is trained on the Pile, which is weighted toward academic text, code and scraped web. SmolLM2 is trained on FineWeb-Edu and the SmolLM corpus, aggressively filtered for educational prose and
containing very little literary fiction.

That is a second instance of the Phi/Mistral design, which is the tightest result in the project, at roughly one tenth the compute. A secondary reason is that the Pile's component list is public, so "was Finnegans Wake in pretraining" is a question about
a documented corpus rather than an assumption, which bears on the nv-recall memorisation test.

## numbers

Taken from `EleutherAI/pythia-1.4b`'s own `tokenizer.json` run against `wake_lexicon.txt`.

| quantity | value |
|---|---|
| `len(tok)` before injection | **50,277** |
| embedding matrix rows before | 50,304 |
| padding rows, unreachable by any id | **27** |
| lexicon entries, non-blank | 44,990 |
| duplicates in the lexicon | 0 |
| already keys of the base vocabulary | **598** |
| tokens added | **44,392** |
| `len(tok)` after injection | **94,669** |
| Wake share of vocabulary | **46.89%** |
| LINEUP.md planning figure | 46.9% |
| trainable parameters | 193,882,112 |
| of which Wake rows | 90,894,336 (44,392 x 2,048) |
| embedding tensor, bf16 | 388 MB |
| with gradient and Adam states | 1,551 MB |
| `embeddings_pre.pt`, fp32 | 776 MB |
| `wake_rows.pt`, fp32 | 364 MB |
| effective batch | 16 |
| max abs gradient on pretrained rows | exactly 0 |

The Wake share landing on 46.89% against a 46.9% planning figure is the single best sign that the injection does what the lineup assumed of it, and it is worth reading first because every cross-arm comparison on the Wake-share axis depends on it.

Block count is the one figure not derivable without running the tokenizer. The estimate is 850 to 900 blocks, so roughly 780 train and 87 val, about 49 steps per epoch, and about 61 epochs over 3,000 steps. Outside 700 to 1,100 blocks, something
in the injection or the probe did not behave as described below and the run should stop rather than continue.

## the boundary

GPT-NeoX pads its embedding matrix to a multiple of 128. Every prior P1 in the lineup takes the new-token boundary from `get_input_embeddings().weight.shape[0]`, which on every Llama-family model equals the tokenizer length, so the two agree and
the bug is invisible. Here they differ by 27.

Three figures, and only one of them is the boundary:

- **50,277** is `len(tok)`, and it is `VOCAB_BEFORE`. Everything downstream uses it.
- **50,304** is `config.vocab_size` and the matrix row count. It is never a boundary.
- **50,254** is the `model.vocab` entry count in `tokenizer.json`, excluding the 23 whitespace `added_tokens` that occupy ids 50,254 to 50,276. It was the script's `EXPECTED_TOKENIZER_LEN` and is now corrected, because a NOTE that fires on every run trains the eye to ignore the one diagnostic whose job is to be noticed.

Rows 50,277 to 50,303 fall inside the Wake block, and the tier-2 spherical initialisation writes over the entire block including them, so the padding gap is genuinely closed.

## the 598 entries that cannot train

598 of the 44,990 lexicon entries are already keys of the base vocabulary, so `add_tokens` skips them and they keep a pretrained row at an id below `VOCAB_BEFORE`, where `mask_grad` zeroes the gradient. They are byte-level BPE
fragments that happen to exist as standalone tokens without a leading space: `omination`, `umberland`, `versation`, `stown`, `agues`, `iveness`, `uration`, `aughter`, `acity`, and 589 others.

They are in the training text and in the morpheme groups, and their embeddings cannot move. This is the Pythia form of the 53 frozen Phi rows found on 29 November, at 1.3% rather than near-total, and it is benign at that scale only if it is
recorded now rather than discovered during P3.

Two consequences:

1. Any P3 morpheme pair whose example is one of the 598 has to be dropped, as the Phi P3 already does for frozen pairs. The count should be taken before P3.
2. The P1 drift analysis treats rows below `VOCAB_BEFORE` as the frozen control, and 598 of those are Wake words, so the control is not purely non-Wake. At 598 of 50,277 this does not move the control mean, but the claim should be stated with the impurity named.

### the P3 exposure

Running the 598 against `wake_embedding_groups.jsonl`:

| quantity | value |
|---|---|
| morpheme groups | 258 |
| group examples, total | 6,048 |
| examples that are frozen | **23 (0.38%)** |
| groups containing at least one frozen example | 17 |
| groups with 5 or more examples and 25% or more frozen | **0** |

Worst-affected groups are `-ed` at 3 of 419, `-er` at 3 of 244, and `-sy` at 2 of 12. Nothing above 17%, and the one group at 17% has twelve examples.

**``the frozen rows do not threaten P3 on this arm.** Dropping 23 of 6,048 pairs is below the resolution of the permutation null, and no group loses enough supervision to change its own z-score. 

## the bare space, and surprisal

GPT-NeoX is byte-level BPE, and added tokens are matched literally before pre-tokenisation. So ` riverrun` in running text becomes two tokens, the single-space byte token and then `riverrun`, rather than one. This is expected and the script's
probe has always surfaced it. Two downstream figures depend on it.

**Token counts.** Every Wake occurrence costs two tokens, so the corpus inflates and steps-per-epoch is not comparable to the SentencePiece arms at equal `MAX_STEPS`.

**Surprisal.** Mean per-token surprisal is not comparable across arms when one arm spends two tokens per Wake word and the others spend one. `surprisal_extract.py` already aggregates per-word by summing subword surprisals over `enc.word_ids()`,
which is Hale's unit and the one to report. The open question is whether `word_ids()` assigns the bare space and the following added token the same word id. If it does, per-word sums are comparable. If it does not, the Pythia sums omit the
space's contribution while the Llama sums include it inside the word, and the arms differ by a term rather than by a model property.

## bf16

Training is pure bf16 with no fp32 master weights. `wte.weight` is bf16 and AdamW creates `exp_avg` and `exp_avg_sq` with `zeros_like`, so the whole update path is bf16. bf16 carries 8 mantissa bits, so representable values at magnitude `m` are
spaced about `m / 256` apart.

An Adam step is `lr * m_hat / (sqrt(v_hat) + eps)` with the ratio of order 1, so the per-element update is of order `lr`. The onset of rounding is the first step where `lr(s) < std / 512`, under cosine decay from 2e-4 with 150 warmup steps over 3,000:

| `base std` | onset step | % of run |
|---|---|---|
| 0.010 | 2424 | 81% |
| 0.015 | 2288 | 76% |
| 0.020 | 2170 | 72% |
| 0.025 | 2063 | 69% |
| 0.030 | 1963 | 65% |

The script prints the real `std`, so this is read rather than assumed. Elements below the median magnitude keep moving longer, so the effect is a gradual freeze over the last third rather than a cliff.

This is not a Pythia defect. Every bf16 arm in the lineup has it, which makes it a shared property rather than a between-arm confound. It matters because the P1 write-up will want to say whether the embedding converged, and "the Wake rows stopped moving
after step 2,200" has two readings. **Record `base std` and the derived onset step beside the drift figures so the two are never conflated.**

## decisions 

### save cadence is a time budget

`SentryMirror` copytrees the local checkpoint, which includes `optimizer.pt` at 776 MB of bf16 Adam moments, so each mirror is 1.156 GB, plus 380 MB for the `FULL_CHECKPOINTS` directory and 364 MB per embedding snapshot.

At an estimated 13 s/step, 3,000 steps is about 10.8 hours across three or four sessions:

| `SAVE_STEPS` | save every | Drive I/O as share of run | work lost when a session dies |
|---|---|---|---|
| 50 | 11 min | 9 to 14% | 11 min |
| 200 | 43 min | 2 to 3.5% | 43 min |

**`SAVE_STEPS = 200`.** It caps lost work under an hour and takes I/O to a rounding error. At 50 the run spends about an hour writing files, a quarter of a session's steps.

**`optimizer.pt` stays in the mirror.** Dropping it would cut 67% of the mirror's write time, but at three or four cross-session resumes the cost is restarting the Adam moments at zero each time. With no space to save, that trade goes the other way.

**`PRUNE_EMB_SNAPS = False`.** Thirty snapshots at `EMB_SNAP_STEPS = 100` is 10.9 GB, 0.5% of the quota, and the snapshot series is the only record of how the Wake block moved. No checkpoint reconstructs it, and it is the raw material for the
summer lens study. `prune` was deleting most of it, which was correct under a 15 GB cap and is indefensible under 2 TB.

## the etym lens 

Using the Wake-trained models with a logit lens and a tuned lens to study competitor interference in the forward pass, that is, how a Wake token is actually produced in the final layer. 

**Intermediate state.** Handled, and now handled better: `PRUNE_EMB_SNAPS = False` keeps the full trajectory.

**Bit-exact reproducibility of the forward pass.** This is the real exposure. P1 trains under `load_in_4bit` with NF4 and double quantisation, which is deterministic for a given bitsandbytes build and not across builds. By summer the Colab image will
have moved. Two things were added for it:

1. Library versions are recorded in the summary JSON: python, torch, cuda, transformers, peft, accelerate, bitsandbytes.
2. A printed note that any later study reading the residual stream should load the checkpoint **unquantised** and inject `final/embeddings.pt`, rather than reproducing the 4-bit training stack. Pythia-1.4B is 2.8 GB in bf16 and fits a T4
   for inference, so there is no reason to quantise for analysis, and NF4 error is of the same order as the layerwise effects a lens measures.

`_PROBE` and its post-injection token ids are also written to the summary JSON, so the dissertation uses the identical probe rather than a retyped one.
The step time, which is estimated at 13 s/step and on which the whole save-cadence
argument rests. If it comes in above 20 s/step the cadence should be revisited
upward, not downward.

