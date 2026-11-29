# Phi-3.5-mini-instruct, Phase 2: results

> "it the head sp streetdoor the we but virgilances. the languages, So bulbubly" (Phi P2 Quote) 

Analysis of the completed P2 run and of the generation battery at `checkpoint-800`, run 28 November 2026.

Phi is one arm of a controlled two-by-two in which vocabulary size, Wake share, initialisation radius, model family, evaluation cadence and all hyperparameters are matched, and the pretraining corpus is the only free variable. 
Mistral-7B is the other arm. The question the design was built to ask is whether a model pretrained on filtered synthetic and textbook data can reach the register of *Finnegans Wake* at all, or only fit to it. This document reports 
that the two come apart, and that the answer is different for each.

## 1. Configuration

| | |
|---|---|
| Base model | `microsoft/Phi-3.5-mini-instruct` |
| Quantisation | 4-bit NF4, double quant, fp32 CPU offload |
| Base vocabulary (padded matrix) | 32,064 |
| Total vocabulary after injection | 76,511 |
| Injected Wake rows | **44,447** |
| P1 source | `wake2vec_phi35_p1/full_checkpoints/step_0300` |
| LoRA | r = 8, alpha = 16, dropout 0.1 |
| LoRA targets | `qkv_proj`, `gate_up_proj`, `down_proj` |
| Embeddings in P2 | frozen, asserted at launch |
| Learning rate | 2e-5, cosine, 10% warmup (300 steps) |
| Steps | 3,000 |
| Effective batch | 16, sequence length 512 |
| Epoch | 40 steps, that is 640 blocks |
| Evaluation | every 100 steps |
| Hardware | free-tier Colab T4 |

The injected-row count is read off the live resize, 32,064 to 76,511, rather than from the lexicon file, which holds 44,990 entries before case folding and deduplication.

## 2. The loss curve

Best held-out loss 8.346755 at `checkpoint-800`, set on 27 September and never approached again across the remaining 2,200 steps. Final state at step 3000: training 7.431602, validation 8.562901.

| Step | Train | Val | gap |
|------|-------|-----|-----|
| 800 | 8.033964 | **8.346755** | +0.312791 |
| 1500 | 7.690470 | 8.453347 | +0.762877 |
| 2000 | 7.525141 | 8.522264 | +0.997123 |
| 2500 | 7.432528 | 8.556354 | +1.123826 |
| 2900 | 7.397292 | 8.565683 | +1.168391 |
| 3000 | 7.431602 | 8.562901 | +1.131299 |

![P2 Loss Curve](p2_phi35_loss_curve.png)

The run ends 0.216146 above its own floor, with a gap 3.617 times the one at the selected checkpoint. It spent 73.3% of its steps, and 57.6% of its integrated learning rate, moving away from the checkpoint it would select.

Per-interval details, the scoping of the divergence claim, and two retracted readings are in `DEVLOG_1128_PHI.md`. Two points to note:

- The training column is not readable point to point. Across the ten intervals from step 2000 to the end it carries 5.32 times the interval standard deviation of the validation column (0.024421 against 0.004587), because the logged value is a mean
  over the preceding 50-step window, about 800 block draws against a 640-block epoch, while the held-out set is fixed. Differences below roughly 0.04 in that column are not changes in the model.
- The divergence accelerated where the measurement had resolution. Normalised by integrated learning rate, the validation rise per unit of optimisation applied increases monotonically across steps 800 to 2500. After that the cosine schedule has
  reduced the learning rate below 10% of peak and the normaliser approaches zero, so the quantity diverges for arithmetic reasons. Report the acceleration scoped to 800 through 2500 and the final 500 steps as flat within resolution.

## 3. Generation setup

### 3.1 Implementation

The battery initially failed. Phi-3.5 was loaded with `trust_remote_code=True`, which binds a `modeling_phi3.py` snapshot pinned at commit `2fe1924` (2024). That file calls `DynamicCache.seen_tokens`, `get_max_length()` and `get_usable_length()`, all 
since removed. Training was unaffected; the breakage appears only at generation, which is the worst place for it to surface.

The fix was to drop `trust_remote_code` and use the native `Phi3ForCausalLM`, which carries the same module names and therefore loads the adapter unchanged. Confirmed with `type(model).__module__`, which reports `transformers.models.phi3.modeling_phi3`.

### 3.2 Parity

| | vendored | native | difference |
|---|---|---|---|
| `lora_B[ckpt800]` norm | 4.778388 | 4.778390 | 2e-6 |
| ckpt800, 8 held-out blocks | 8.354656 | 8.362056 | +0.007400 |

The adapter norms agree to six significant figures, so the weights are identical. The loss moves 0.09% relative, attributable to the attention kernel (native defaults to sdpa; the vendored file used eager). Both eight-block figures sit inside 
sampling error of the full-set 8.346755, which is +0.0079 and +0.0153 respectively. 

### 3.3 The LoRA contribution in isolation

An adapter-creation cell was run in place of the adapter-loading cell, leaving a second adapter named `default` at its zero initialisation (`lora_B` norm exactly 0.000000 over 96 tensors). Since a zeroed LoRA contributes nothing, the comparison 
against it is a comparison against no adapter at all, that is base Phi plus the P1 embedding matrix:

| | 8 held-out blocks |
|---|---|
| `checkpoint-800` adapter | 8.362056 |
| no adapter (P1 embeddings only) | 11.176700 |
| **LoRA contribution** | **2.814644 nats** |

This was not a planned measurement. It isolates what the rank-8 adapter buys over the embedding injection alone, and nothing else in the project had measured it. 

Generation used `set_adapter("ckpt800")`, so every sample below comes from the step-800 adapter. Confirmed by active-adapter name, by a `lora_B` norm distinct from every other loaded adapter, by an unchanged embedding Frobenius norm of 404.0867 
(P2 freezes the embedding), and by `global_step 800` read from the checkpoint's `training_state.pt`.

## 4. Memorisation

The nv-recall test, on the standard Qwen set: the longest contiguous word sequence shared between the generated text and `FW_TEXT.txt`, case folded, across all nine samples.

| | |
|---|---|
| Generated word tokens | 2,349 |
| Corpus word tokens | 219,530 |
| Shared 2-grams | 1,110 |
| Shared 3-grams | 76 occurrences, 68 distinct |
| Shared 4-grams | **0** |

**The longest span shared with the training text is three words.** Every one of the 68 distinct instances is a function-word sequence: `and of the`, `all in your`, `he was of`, `at with a`, `for all his`.

Qwen's battery set the reporting standard at five high-frequency function words. **Phi is cleaner than Qwen on this test.** There is no memorisation signal.

## 5. Lexical access

| | |
|---|---|
| Distinct lexicon entries appearing | **173** |
| Of those, outside an ordinary English wordlist | **115** (66%) |
| Share of generated word tokens drawn from the lexicon | **10.60%** |

Phi's P1 produced base-vocabulary noise containing not one Wake token, the least favourable prior in the lineup. Its P2 at step 800 draws better than one word in ten from the injected lexicon.

The coinages are not merely rare single words. The set includes multi-morpheme portmanteaux and compounds: `patrecknocksters`, `crickcrackcruck`, `zimmerminnes`, `whoewaxed`, `busspleaches`, `pinchapoppapoff`, `everyelsesbody`, `deffwedoff`, `wolfsbelly`, `o'cronione`, `thorstyites`,
`porterpease`, `capecloaked`, `buntingcap`, `savingsbook`, `soundhearing`, `streetdoor`, `supercrowd`, `onboiassed`, `fullstoppers`.

**Filtered textbook pretraining does not block the Wake lexicon.**

## 6. Syntactic collapse

| | generated | `FW_TEXT.txt` |
|---|---|---|
| Top-10 token share | **48.9%** | 22.6% |
| Type/token ratio | 0.214 | 0.263 |

Nearly half the output is ten function words, more than double the corpus figure. The coinages appear inside a collapsed function-word matrix with stray whitespace runs and punctuation sequences, not inside clauses.

This is neither memorisation nor fluent Wake. It is a third outcome, and it is the one the two-by-two was built to be able to name: **the lexicon is accessible and the syntactic fit is not.**

## 7. The register lives in the tail

The single most informative result is the temperature dependence. Nine samples, six temperatures, 2,349 word tokens.

| temperature | tokens | lexicon share | coinage types | type/token | top-10 share |
|---|---|---|---|---|---|
| 0.5 | 154 | **3.90%** | 5 | 0.318 | **68.8%** |
| 0.7 | 215 | 9.30% | 16 | 0.372 | 56.7% |
| 0.9 | 259 | 6.95% | 13 | 0.351 | 54.8% |
| 0.9 | 259 | 6.56% | 13 | 0.390 | 48.3% |
| 1.0 | 276 | 8.70% | 16 | 0.391 | 52.5% |
| 1.1 | 299 | 13.71% | 30 | 0.425 | 45.2% |
| 1.1 | 301 | 11.96% | 26 | 0.392 | 47.8% |
| 1.1 | 284 | 15.85% | 34 | 0.444 | 45.4% |
| 1.2 | 302 | **13.91%** | 31 | 0.434 | **49.0%** |

Correlations with temperature across the nine samples:

| | r |
|---|---|
| lexicon share | **+0.822** |
| type/token ratio | +0.877 |
| top-10 token share | -0.903 |

Lexicon share rises **3.6 times** from temperature 0.5 to 1.2. Within-condition spread is small enough for the trend to carry: the two samples at 0.9 give 6.95% and 6.56%, and the three at 1.1 give 13.71%, 11.96% and 15.85%, mean 13.84 with standard deviation 1.95.

At temperature 0.5 the output is 68.8% top-ten function words and 3.90% lexicon. **The Wake vocabulary is not at the mode of the distribution. It is in the tail.** Near-greedy decoding from a model that has just spent 800 steps on 
*Finnegans Wake* returns almost pure function-word repetition; the injected register only surfaces under sampling pressure.

This is the generation-side counterpart to the embedding geometry. The injected rows sit at near-orthogonality to the base vocabulary with no interpretable nearest neighbours (see `../outputs/knn_orthogonality.md`), and 22% of the lexicon has no 
contextual exposure in the corpus at all, with a further 71% having exactly one. Rows that thin are rows that cannot win a greedy argmax against high-frequency base tokens. The same sparsity that makes the neighbourhoods uninterpretable keeps the coinages off the mode.

## 8. What this establishes, and what it does not

**Established.**

1. `checkpoint-800` is Phase 2's answer for Phi, by held-out loss, with no subsequent checkpoint within 0.2 of it.
2. No memorisation signal: longest shared span three words, all function words, cleaner than Qwen.
3. Filtered textbook pretraining does not prevent access to the injected Wake lexicon. P1 produced zero Wake tokens; P2 at step 800 produces 10.60%.
4. It does not deliver Wake syntax. Function-word concentration is more than double the corpus figure.
5. Lexical access is strongly temperature dependent, r = +0.822, and near-absent at low temperature.
6. The rank-8 adapter is worth 2.814 nats over the embedding injection alone.

**Not established.**

- Whether the syntactic collapse is specific to filtered pretraining or is general to this protocol at this scale. Mistral's battery is the control and has not been analysed on the same measures. Until it is, (4) is a fact about Phi, not a fact about textbook pretraining.
- Whether the coinages are used in morphologically coherent positions. The reverse-parse of generated coinages against the morpheme inventory is not yet run, and is the natural next measurement.
- The 115 coinage count is an upper bound. The wordlist used lacks ordinary English items such as `hypothecated` and `strayed`, which were therefore scored as Joyce's.
- Counting used the full 44,990-entry `wake_lexicon.txt` against 44,447 injected rows, so a small number of matched types may not correspond to injected tokens.
