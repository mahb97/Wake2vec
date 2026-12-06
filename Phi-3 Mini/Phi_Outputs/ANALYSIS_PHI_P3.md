# Phi-3.5-mini-instruct, Phase 3: results

Wake2vec. Analysis of the completed P3 run under strong lambdas, terminated by early stopping at step 350 on 4 December.

Post-training analysis run 6 December.

Phi is the textbook-pretrained arm of a controlled two-by-two against Mistral-7B, in which vocabulary size, Wake share, initialisation radius, evaluation cadence and every hyperparameter are matched and the pretraining corpus is the only free 
variable. Mistral is the only arm in the lineup whose morpheme geometry moved substantially, so this run asks whether that result survives the change of corpus.

It does not survive at Mistral's magnitude. The morpheme geometry moved, by 5.4 permutation standard deviations and in 92 of 95 groups, and the total movement is a twenty-second of Mistral's. This document reports the size of that movement, 
establishes that it was approaching a ceiling rather than running out of learning rate, and records that the ceiling itself lies below the weaker of the two pre-registered predictions.

## 1. Configuration

| | |
|---|---|
| Base model | `microsoft/Phi-3.5-mini-instruct` |
| Quantisation | 4-bit NF4, double quant, fp32 CPU offload |
| Attention | `sdpa`, `trust_remote_code` off |
| Base vocabulary (padded matrix) | 32,064 |
| Base model's own vocabulary | 32,011 |
| Frozen injected Wake rows below the boundary | 53 |
| Total vocabulary | 76,511 |
| Trainable Wake rows | **44,447** |
| Hidden dimension | 3,072 |
| P3 adapter source | `wake2vec_phi35_p2_lora/full_checkpoints/step_0800` |
| P3 embedding source | `wake2vec_phi35_p2_lora/embeddings_frozen.pt` |
| LoRA | r = 8, alpha = 16, dropout 0.1 |
| LoRA targets | `qkv_proj`, `gate_up_proj`, `down_proj` |
| Embeddings in P3 | Wake rows unfrozen under a gradient mask |
| Learning rate | 2e-5, linear, 10% warmup (100 steps) |
| Steps configured | 1,000, early stop patience 6 |
| Steps run | **350** |
| Effective batch | 16, sequence length 512 |
| Cadence | save, eval and log every 25 steps |
| Morpheme loss | cosine, `LAMBDA_MORPH` 1.0 |
| Device loss | triplet, `LAMBDA_DEVICE` 2.0, 64 triplets per step |
| Repulsion, norm | 0.05 and 0.01 |
| Hardware | free-tier Colab T4 |

Supervision after filtering: **95 morpheme groups holding 908 word-base pairs**, and 5 device groups holding 2,123 words. 4,033 pairs were dropped by `MORPH_MOVABLE_ONLY` as frozen on both sides, and the strip exclusion removed the ten inflectional 
and orthographic groups. 705 Wake rows appear as the word half of a morpheme pair.

The gradient mask is exact. `[MASK CHECK] max |delta| on base rows [0:32064]: 0.00000000` after 350 steps, so every drift and treated-versus-control figure below rests on a verified premise rather than an assumed one.

## 2. The run

350 steps in 703.8 minutes, 120.65 s/step inclusive of evaluation and saving. Pure step time is about 110.6 s/step, which puts the evaluation and save cycle at roughly 251 seconds, and at a 25-step cadence that is 4% of wall clock.

Early stopping fired. Best validation composite was 9.444467 at step 200, and six consecutive evaluations failed to improve on it, so the run halted at step 350 of a configured 1,000. The 4 December entry establishes that the stop was
correct: the derived held-out LM left its noise band at step 225 and reached +0.045 over the P2 source by step 350, so the composite was tracking a real degradation.

Section 5 shows that the stop cost the morpheme result very little, which was not knowable on 4 December.

## 3. The loss series

`eval_loss` is the **composite**, because `prediction_step` is not overridden. It is the LM loss plus the weighted auxiliaries and is not comparable to any figure from P1 or P2.

| Step | train composite | val composite | gap | derived val LM | vs P2 8.346755 |
|---|---|---|---|---|---|
| 25 | 9.096439 | 9.456435 | 0.360 | 8.361 | +0.014 |
| 50 | 9.030458 | 9.455248 | 0.425 | 8.360 | +0.013 |
| 75 | 9.086753 | 9.444990 | 0.358 | 8.350 | +0.003 |
| 100 | 8.983758 | 9.453638 | 0.470 | 8.359 | +0.012 |
| 125 | 8.968607 | 9.448398 | 0.480 | 8.354 | +0.007 |
| 150 | 8.979393 | 9.447788 | 0.468 | 8.354 | +0.007 |
| 175 | 8.893648 | 9.450555 | 0.557 | 8.357 | +0.010 |
| 200 | 8.875222 | **9.444467** | 0.569 | 8.351 | +0.004 |
| 225 | 8.900768 | 9.457663 | 0.557 | 8.365 | +0.018 |
| 250 | 8.799198 | 9.468999 | 0.670 | 8.376 | +0.029 |
| 275 | 8.867344 | 9.461122 | 0.594 | 8.368 | +0.021 |
| 300 | 8.727112 | 9.467380 | 0.740 | 8.375 | +0.028 |
| 325 | 8.752784 | 9.483406 | 0.731 | 8.391 | +0.044 |
| 350 | 8.750963 | 9.483272 | 0.732 | 8.391 | +0.045 |

The derived LM is the composite minus the weighted auxiliaries at the same step, which for this run is a near-constant offset of about 1.095. It is the only column comparable to P2, and it is flat inside a +/-0.02 band through step
200 and rising thereafter. The generalisation gap doubles, 0.360 to 0.732, at epoch 8.70 over 637 training blocks.

Component endpoints from the `[LOSS]` log, which are single train microbatch readings at a 25-step cadence:

| | first | last | reference |
|---|---|---|---|
| `L_lm` | 8.0130 | 7.6247 | P2 best val LM 8.346755 |
| `L_morph` | 0.6924 | 0.6892 | Mistral P3 0.6700 to 0.5811 |
| `L_device` | 0.2069 | 0.1945 | lineup band 0.17 to 0.22 |
| `L_repulsion` | 0.000000 | 0.000000 | nonzero once in 224 microbatches |
| `L_norm` | 0.2969 | 0.2969 | constant at four decimal places |

The last logged step is 325, not 350: training stopped at the step-350 evaluation, before the next microbatch could print.

## 4. The morpheme result

The raw loss is not the headline. `L_morph` is bounded but its chance value is not 1.0, because each group's mean direction includes the pair being scored, so random directions self-correlate at about 1/sqrt(n) and small groups score
consistency for free. The floor is group-size dependent and Phi's group sizes are not Mistral's, so only the chance-corrected excess compares across arms.

| quantity | pre | post | delta |
|---|---|---|---|
| `L_morph` | 0.692465 | 0.689086 | -0.003379 |
| direction consistency | 0.307535 | 0.310914 | +0.003379 |
| null mean | 0.701110 | 0.700956 | -0.000154 |
| **excess over chance** | **+0.008646** | **+0.011870** | **+0.003224** |
| z against the null | -14.52 | -19.92 | |
| groups below z = -3 | 9 of 95 | 12 of 95 | +3 |
| pairs in those groups | 119 (13.1%) | 202 (22.2%) | +83 |

The permutation standard deviation is 0.000596 across all fifteen reports, so **the gain is 5.40 standard deviations**. This is a real effect and it is not large. Mistral's matched arm moved +0.0458 to +0.1165, a gain of +0.0707, which is twenty-two times Phi's.

Two further readings agree in direction. The paired direction-consistency delta over the 95 groups is +0.003087 with **92 of 95 groups improving**, and the three groups that crossed z = -3 did so between steps 150 and 225. By pair
count the step-200 crosser is identifiable as `-ess`, 29 pairs, which the per-group table shows moving from z = -2.15 to z = -3.47.

The null mean itself barely moves, 0.701110 to 0.700956 across 350 steps. That is expected and worth recording: the permutation shuffles group labels over a fixed set of direction vectors, and the rotations P3 applies are too small to
change their distribution. It also means that for this arm the excess and the raw loss move one for one, which is not generally true and should not be assumed on the arms still running.

### 4.1 Against the pre-registered rule

Mistral calibrates the mechanism rule: a ratio of 2.543 and a gain of +0.0707. For Phi's baseline of +0.008646 the multiplicative branch predicts **+0.0220** and the additive branch **+0.0793**.

| | excess | ratio to baseline |
|---|---|---|
| baseline (pre) | +0.008646 | 1.000 |
| **observed at step 350** | **+0.011870** | **1.373** |
| multiplicative prediction | +0.0220 | 2.543 |
| additive prediction | +0.0793 | 9.172 |

The observed endpoint is below both branches: a quarter of the multiplicative gain and a twenty-second of the additive one. On 4 December this was recorded with the caveat that the run had covered only 350 of 1,000 steps, so the full
schedule might still have reached the lower branch. Section 5 closes that.

## 5. The trajectory, and the deceleration resolved

The 4 December entry closed on a confounded question. The morpheme descent was decelerating, and two explanations predicted nearly the same endpoint: the schedule explanation, in which the rate tracks a decaying learning rate, and
the asymptote explanation, in which it tracks distance to a floor. The `.4f` `[LOSS]` print could not separate them.

Every save holds the Wake rows and the base block is bit-identical to the pre-training snapshot by the mask check, so each step's full matrix reconstructs exactly and the chance-corrected excess is recoverable at save
resolution. Warmup ends at step 100, so the LR factor is s/100 below that and (1000 - s)/900 above it.

| step | `L_morph` | excess | per step (x1e-6) | LR factor | rate / LR (x1e-6) |
|---|---|---|---|---|---|
| 25 | 0.692448 | +0.008662 | | | |
| 50 | 0.692364 | +0.008741 | 3.2 | 0.375 | 8.5 |
| 75 | 0.692164 | +0.008932 | 7.6 | 0.625 | 12.2 |
| 100 | 0.691808 | +0.009270 | 13.5 | 0.875 | 15.4 |
| 125 | 0.691354 | +0.009703 | 17.3 | 0.986 | **17.5** |
| 150 | 0.690956 | +0.010083 | 15.2 | 0.958 | 15.9 |
| 175 | 0.690604 | +0.010420 | 13.5 | 0.931 | 14.5 |
| 200 | 0.690280 | +0.010729 | 12.4 | 0.903 | 13.7 |
| 225 | 0.689998 | +0.010999 | 10.8 | 0.875 | 12.3 |
| 250 | 0.689766 | +0.011221 | 8.9 | 0.847 | 10.5 |
| 275 | 0.689571 | +0.011407 | 7.4 | 0.819 | 9.0 |
| 300 | 0.689383 | +0.011586 | 7.2 | 0.792 | 9.1 |
| 325 | 0.689225 | +0.011737 | 6.0 | 0.764 | 7.9 |
| 350 | 0.689086 | +0.011870 | 5.3 | 0.736 | **7.2** |

The last column is the descent rate with the schedule divided out, and it settles the question. Between the peak at step 125 and the end the raw rate falls 69%. The schedule over that span falls 25%. The rate per unit learning
rate falls **59%**, which the schedule cannot account for. The descent was approaching a ceiling, not running out of learning rate.

Fitting a ceiling on the assumption that the rate is proportional to distance from it gives a stable answer, unlike the same fit on the 8B arm where the `.4f` resolution left it unconstrained:

| block pair | ceiling excess |
|---|---|
| 100-125 against 325-350 | +0.01342 |
| 150-175 against 325-350 | +0.01334 |
| 200-225 against 325-350 | +0.01313 |

**The asymptotic ceiling is +0.0133**, a gain of +0.0047 from baseline, or 7.8 permutation standard deviations. Integrating the fitted approach over the remaining schedule puts step 1,000 at **+0.01282**.

This is the result that changes the 4 December reading. The multiplicative branch predicts +0.0220. The ceiling is +0.0133. Phi does not reach the weaker of the two pre-registered predictions **at infinite steps**, let alone at step
1,000. The shortfall is not an artefact of the early stop.

It also answers whether to resume from `checkpoint-350`. The remaining 650 steps would buy +0.00095 of excess, 1.6 permutation standard deviations, for roughly 22 hours of compute, against a held-out LM already +0.045 over the
source and rising. The run stopped at the right place for both objectives, which on this arm do not conflict.

## 6. Which groups moved

The sharp test of the multiplicative mechanism is not the global number but whether movement concentrates in groups that already carried structure.

| morpheme | n | z pre | z post | dz | excess gained |
|---|---|---|---|---|---|
| `-x` | 7 | -1.17 | -1.96 | -0.79 | +0.00677 |
| `-ory` | 9 | -0.30 | -1.04 | -0.75 | +0.00592 |
| `-sy` | 8 | -1.18 | -1.88 | -0.70 | +0.00588 |
| `-id` | 3 | -0.50 | -0.87 | -0.36 | +0.00574 |
| `-en` | 11 | -1.50 | -2.29 | -0.80 | +0.00557 |
| `-ious` | 10 | -0.84 | -1.60 | -0.76 | +0.00545 |
| `-ess` | 29 | -2.15 | **-3.47** | -1.31 | +0.00516 |
| `-ness` | 17 | -0.48 | -1.46 | -0.98 | +0.00513 |
| `-ive` | 7 | -0.68 | -1.20 | -0.52 | +0.00507 |
| `dis-` | 5 | -7.56 | -8.01 | -0.44 | +0.00490 |
| `re-` | 43 | -0.87 | -2.30 | -1.43 | +0.00448 |
| `-ation` | 7 | -0.33 | -0.84 | -0.51 | +0.00430 |
| `in-` | 27 | -0.30 | -1.38 | -1.08 | +0.00429 |

The ordering does **not** support the amplification reading on this arm. The groups that already carried the most structure are `dif-` (z = -12.9 at step 25), `suc-` (-12.0), `-s'` (-8.3), `dis-` (-7.6), `-ion` (-7.4) and `bi-`
(-5.3). Of those only `dis-` appears among the largest movers, and it gained less than seven groups that started near chance. The Latinate nominalisation cluster the mechanism predicts should lead is split: `-ation` is thirteenth and
`-ion` is absent from the table entirely, despite entering at z = -7.4.

So on Phi the loss spread small gains broadly rather than amplifying the groups that already had structure. That is the opposite of what the multiplicative mechanism predicts, and it is consistent with the global
finding that the arm falls short of the multiplicative branch. The Mistral ordering is the comparison that decides whether this is corpus-dependent or a property of starting near chance, and it has not yet been extracted.

One caution on reading this table. The per-group z values carry sample size, so `-id` at 3 pairs and `re-` at 43 pairs are not on a common scale, and the excess column is the one to rank by. The six strongest groups by z are stable
across all fourteen checkpoints, which means the structure that existed at step 25 was already there before P3 and is P1 and P2 work.

## 7. Treated against control

Every Wake row is unfrozen, so untouched rows still receive LM gradients and simply never receive auxiliary ones. Treated is therefore LM plus auxiliary, control is LM only, and the difference isolates the auxiliary effect.

| subset | n | iso pre | iso post | iso delta | drift cos | drift L2 | rotation |
|---|---|---|---|---|---|---|---|
| treated (LM + aux) | 1,890 | 0.999967 | 0.999967 | +0.0000001 | 0.999880 | 0.01764 | 0.89 deg |
| control (LM only) | 1,890 | 0.999959 | 0.999959 | -0.0000001 | 0.999827 | 0.02423 | 1.07 deg |

Treated rows are 1,890 of 44,447, which is 4.3%, so aggregate Wake-region metrics dilute any effect by a factor of 24. That is why the aggregate isotropy delta of -0.000016 in Section 8 is not evidence of a null.

**The result is the opposite of the instrument's expected direction and the printed note is miscalibrated for it.** The script's `READ` line says that a lower treated `drift_cos` means treated moved more. Treated `drift_cos` is
*higher* than control, and treated `drift_L2` is 27% *lower*. The rows that received the morpheme and device gradients moved **less** in total than size-matched rows receiving only LM gradients.

Two readings are available and the data here cannot separate them.

The first is mechanical and coherent with everything else in this document. `L_morpheme` is a constraint: it requires that the difference between a word's embedding and its base's embedding align with the group mean. A row under a
constraint moves along fewer directions than one under the LM gradient alone, so it accumulates less displacement while its *relative* geometry changes measurably. The morpheme excess moved 5.4 standard deviations while the rows
carrying it rotated 0.89 degrees against the control's 1.07. The loss performed a small rotation inside a tight neighbourhood, not a displacement.

The second is a confound and it is a defect in the design. The control is matched on **count only**, not on token frequency in the training corpus. Treated rows are by construction words with recognisable morphology, and
nothing has been checked about how often they appear in the Wake relative to a random Wake row. If treated rows are rarer they receive less LM gradient, and the entire difference follows from that with no auxiliary effect at all.

Frequency-matching the control is the fix and it is not optional before this figure is quoted. Until then, the treated-versus-control drift comparison does not isolate what it claims to isolate, and only the permutation null in Section
4 carries the auxiliary result.

The isotropy half is unaffected by the confound and is clean: both subsets are immobile to seven decimal places. The auxiliary losses changed the morpheme-direction geometry without changing isotropy at the rows they touched.

## 8. The geometry the instruments could not see

This section exists to record what did *not* move, because four standard instruments returned nulls on a run where the permutation null returned 5.4 standard deviations.

**Isotropy.** The Wake region entered at 0.998335 and left at 0.998319, a delta of -0.000016. Phi sat on the lineup attractor of 0.998 throughout, where every model except Mistral has sat. Mistral entered its P3 at 0.995 and was the arm
whose morpheme loss moved substantially.

**Pairwise cosine.** New-new mean 0.0026 with std 0.0188, against base-base 0.0000 and base-new 0.0000. The KS test against base-base gives D = 0.0562 at p effectively zero, which is a significant difference of negligible size driven
by the 0.0026 mean shift. Mistral entered P3 with new-new at 0.0528, twenty times higher.

**Intrinsic dimensionality.** Both populations need at least 100 principal components for 90% of variance, which is the ceiling the cell requests, so the reported "101 PCs" is not a measurement. The top component explains 0.0005 of
base variance and 0.0007 of new. This is a near-uniform eigenspectrum, which is what near-perfect isotropy looks like, and it is a known false alarm in this analysis cell rather than a finding.

**Nearest neighbours.** Every sampled Wake token's top base-vocabulary neighbour sits at cosine 0.060 to 0.086, which is indistinguishable from orthogonal at this dimensionality. After P1, P2 and P3 the injected rows have
no semantic anchoring to the base vocabulary at all.

**Norms.** Base rows mean 1.1083 with std 0.0154. Wake rows mean 1.6691 with std 0.0027, which is 1.506 times the base mean, the spherical initialisation multiplier. The 53 frozen injected rows, which have never trained in any phase,
sit at 1.6686. **The trained Wake rows are 0.03% from the never-trained ones in norm.** Nothing in three phases of training has moved Wake-row norms, and the five-fold tighter standard deviation shows they have not dispersed either.

`L_norm` reads 0.2969 at all fourteen logged points. The target is 1.1083 and the margin 0.0154, so the Wake rows sit 36 margins outside the hinge and the term is unsatisfied for the entire run. At lambda 0.01 it contributes 0.002969
to a composite near 9.1, which is 0.03%, and it never moved its argument. The 3 December Llama entry retired `L_norm` as a cross-arm measure because it is a readout of the initialisation multiplier. Phi retires it for the complementary
reason: it is inert here while unsatisfied, where on the 8B it is inert because already satisfied.

`L_repulsion` printed nonzero once in 224 logged microbatches, at 0.000021, and is otherwise exactly zero.

The combined reading is the one the 3 December Llama entry reached from the other direction: on these embeddings the instruments were the limiting factor, not the geometry. A permutation null on supervised directions sees a 5.4 sigma
effect in a region that isotropy, pairwise cosine, PCA and nearest-neighbour structure all call featureless.

## 9. The device null, and the centroid table is group size

`L_device` spans 0.1946 to 0.2008 across fourteen step means and never leaves the 0.17 to 0.22 band in any single microbatch. The device null now holds on every arm in the lineup, including both arms whose morpheme loss moved. The
standing diagnosis is unchanged: the triplet loss asks embeddings to cluster by word-formation process while embeddings encode meaning and usage.

Intra-group mean cosines after 350 steps: nonce 0.0013, malapropism 0.0010, portmanteau 0.0013, foreign 0.0012, pun 0.0014. All five are indistinguishable from zero, so no device group has internal coherence.

The inter-group centroid table is the one output in this run that invites misreading, because it shows apparent structure:

| | nonce (757) | malaprop (690) | portman (465) | foreign (150) | pun (61) |
|---|---|---|---|---|---|
| nonce | 1.0000 | 0.3672 | 0.3359 | 0.1602 | 0.1396 |
| malapropism | | 0.9961 | 0.3457 | 0.1484 | 0.0918 |
| portmanteau | | | 0.9961 | 0.1357 | 0.1235 |
| foreign | | | | 1.0000 | 0.0547 |
| pun | | | | | 1.0000 |

A centroid of n nearly orthogonal rows has norm scaling as 1/sqrt(n) plus any shared component, so the cosine between two centroids is that shared component amplified by the square root of both group sizes. If there is no device-specific
structure at all, the ten off-diagonal entries should rank by group size.

Ranking the ten pairs by cosine and by the harmonic mean of their group sizes gives **Spearman rho = 0.964**, with only three adjacent transpositions. The table is group size, not device identity, and it should not be reported as
evidence of stylistic clustering. The confirming check is to recompute it after removing the global mean direction of the Wake block.

## 10. Measurement defects found in this run

Five, all actionable, listed because they affect the arms still running.

**The summary JSON has no `loss` block.** Cell 12 globs `LOCAL_RUN` for `trainer_state.json`, which is a `/content` path that dies with the runtime, so in a fresh analysis session it finds nothing, plots an empty train and
validation panel, and omits `report["loss"]` without a word. The composite series in Section 3 comes from the 3 and 4 December console and is recorded in `DEVLOG_1204_PHI.md`, not from `p3_phi35_summary.json`. Fixed by R3 in
`CELL_RESUME_ANALYSIS_P3.py`, which reads the Drive sentry mirror keyed on checkpoint step rather than on modification time.

**Cell 14 computes in bfloat16.** `E_final` is loaded as bf16 and `analyze_morpheme_group` never casts, so every direction consistency, standard deviation and magnitude in Section 6's companion table is on the bf16 grid. The
unit in last place near 0.5 is about 0.002, and the reported mean delta is +0.003087, so that figure is barely above its own resolution. Cell 14b casts to float32 before the permutation null, which is why the +0.003224 excess is the
number to quote and the +0.003087 consistency delta is not. Cast `E_final` to float before Cell 14.

**The `[LOSS]` morph field is `.4f`.** At a per-block movement of 0.0002 the print carries +/-0.00005, which is a quarter of the signal. This is what made the schedule and asymptote explanations inseparable on 4 December, and it is
why Section 5 had to be reconstructed from saved checkpoints rather than read off the log. Change to `.6f` across the lineup.

**The treated and control sets are matched on count, not frequency.** Section 7.

**`SentryMirror` trusts a directory name across runs.** Found on the 8B arm and recorded in `DEVLOG_1206_LLAMA.md`; the same code path is in this script.

## 11. What this establishes, and what it does not

### Established

That a properly scaled cosine morpheme objective on audited supervision moves the geometry on the textbook-pretrained arm, by 5.40 permutation standard deviations, in 92 of 95 groups, with three groups crossing z = -3.

That the movement was approaching a ceiling rather than running out of learning rate. The rate per unit learning rate falls 59% where the schedule falls 25%, and three independent block pairs put the ceiling at +0.0133 within
0.0003 of each other.

That the ceiling lies below the multiplicative prediction of +0.0220. Phi does not reach the weaker pre-registered branch at infinite steps, so the shortfall is a property of the arm and not of the early stop.

That the early stop was correct on both objectives simultaneously. The remaining 650 steps would have bought 1.6 permutation standard deviations against a held-out LM already degrading.

That the device null holds on a further arm, and that the inter-group centroid table which appears to contradict it is explained at rho = 0.964 by group size.

That the gradient mask is exact to eight decimal places after 350 steps.

That `L_norm` and `L_repulsion` are inert on this arm, the former while unsatisfied by 36 margins.

### Not established

**The mechanism.** The per-group ordering in Section 6 does not show amplification of pre-existing structure: the six strongest groups at step 25 are almost absent from the largest movers, and groups starting near chance
gained most. Whether that is corpus-dependent or a property of starting near chance needs the Mistral per-group ordering, which has not been extracted.

**Whether the auxiliary losses displaced or constrained.** Section 7 reports treated rows moving less than control, which is the opposite of the instrument's expected direction, and the control is not frequency-matched, so
the comparison does not isolate the auxiliary effect. Only the permutation null carries the result until that is fixed.

**The 2x2 conclusion.** Phi is one arm. The comparison against Mistral is confounded by tokenizer reach, which has not been measured, and the two arms have different baseline excesses (+0.008646 against +0.0458), so part of any
difference is how much structure each had for the loss to work on.

**Whether `-ess`, and the two groups that crossed z = -3 at step 175, represent real morphological structure or sample-size effects.** `-ess` holds 29 pairs
and crossed at step 200; the other two crossers hold 54 pairs between them and are not identifiable from the available output.

**Whether the generation gain is attributable to P3.** Section 12 reports lexical variety roughly doubling against P2 and the type/token ratio reaching the corpus value, but the control is P2 generation from the same prompts under
the same seed, which has not been run. Section 12.5 also records that the published P2 battery figures do not reconcile with a recomputation.

## 12. Generation

Ten samples, six temperatures, 2,675 word tokens, from the P3 final checkpoint with the adapter and the full embedding matrix loaded from `final/`.

Everything in this section is computed by one script over both phases, so the P2 column is a recomputation and not the figure printed in `ANALYSIS_PHI_P2.md`. Section 12.5 records that the two do not reconcile. A
word token is a maximal run of Latin letters and apostrophes after case folding; the lexicon is `wake_lexicon.txt` at 44,990 entries; the English reference is the system wordlist at 234,456 lemmas.

### 12.1 P2 against P3, identical code

| | P2 ckpt800 | **P3 final** | `FW_TEXT.txt` |
|---|---|---|---|
| samples | 9 | 10 | |
| word tokens | 2,636 | 2,675 | 219,552 |
| pooled lexicon share | 16.46% | 15.55% | |
| **distinct lexicon entries** | 173 | **309** | |
| of those outside the English wordlist | 132 | **238** | |
| **type/token ratio** | 0.185 | **0.267** | **0.262** |
| top-10 token share | 45.0% | 43.8% | 22.6% |
| longest span shared with the corpus | 3 words | 3 words | |
| shared 4-grams | 0 | **0** | |

The result is not that P3 draws more Wake words. The pooled lexicon share is flat and if anything slightly down. **The result is that it draws far more different ones and repeats itself much less.** Distinct lexicon entries rise
79%, from 173 to 309, on an almost identical token budget, and the type/token ratio rises from 0.185 to **0.267 against the corpus's own 0.262**.

P2 was characterised in its own analysis as a collapsed function-word matrix with coinages embedded in it. On the lexical-variety axis P3 is no longer that. It has reached the Wake's own type/token ratio. On the syntactic axis it
has barely moved: top-10 share falls from 45.0% to 43.8% against a corpus figure of 22.6%, so the output is still about twice as function-word dominated as the thing it was trained on.

That dissociation is the finding. 350 steps of auxiliary geometric pressure bought lexical variety and bought no syntax.

### 12.2 The register is still in the tail

| temperature | tokens | lexicon share | lexicon types | coinages | TTR | top-10 share |
|---|---|---|---|---|---|---|
| 0.5 | 194 | **6.19%** | 12 | 11 | 0.314 | **69.1%** |
| 0.7 | 214 | 11.21% | 22 | 17 | 0.444 | 48.6% |
| 0.9 | 281 | 18.51% | 51 | 38 | 0.502 | 45.6% |
| 0.9 | 276 | 14.86% | 39 | 29 | 0.449 | 46.4% |
| 0.9 | 270 | 14.81% | 40 | 32 | 0.481 | 46.7% |
| 0.9 | 284 | 17.25% | 49 | 38 | 0.500 | 42.6% |
| 0.9 | 298 | 16.78% | 49 | 40 | 0.503 | 44.6% |
| 1.0 | 280 | 16.43% | 45 | 34 | 0.500 | 40.7% |
| 1.1 | 293 | 18.77% | 53 | 43 | 0.502 | 38.6% |
| 1.2 | 285 | **16.49%** | 47 | 36 | 0.481 | 42.5% |

| correlation with temperature | P2 | P3 |
|---|---|---|
| lexicon share | +0.810 | **+0.843** |
| type/token ratio | +0.742 | +0.786 |
| top-10 token share | -0.913 | -0.865 |

The P2 conclusion survives P3 unchanged. At temperature 0.5 the output is 69.1% top-ten function words and 6.19% lexicon, which is *more* collapsed than P2's 66.3% at the same setting. Near-greedy decoding from a model that has now
had three phases of *Finnegans Wake* still returns function-word repetition. The injected register surfaces only under sampling pressure, and the five samples at 0.9 agree closely enough for the trend to carry: 18.51, 14.86,
14.81, 17.25 and 16.78, mean 16.44 with standard deviation 1.59.

One difference from P2 is worth recording. P2's lexicon share rose 3.2 times from 0.5 to 1.2, P3's rises 2.7 times, and P3's single highest reading is at 1.1 rather than 1.2. The curve is flatter because its low end has risen less
than its high end has fallen, which is consistent with variety rather than rate being what changed.

### 12.3 Retrieved, not invented

This is the question the samples raise and the lexicon-share measure cannot answer, because every lexicon hit is by construction a form attested in *Finnegans Wake*. Lexicon share measures retrieval of injected vocabulary. It
cannot show morphological invention.

Checking individual forms against the lexicon and the corpus body separately:

| form | in lexicon | in `FW_TEXT.txt` | verdict |
|---|---|---|---|
| `durlbin` | yes | yes | injected and attested |
| `bloomingrund` | yes | yes | injected and attested |
| `preempson` | yes | yes | injected and attested |
| `inkeptive` | yes | yes | injected and attested |
| `ibi` | yes | yes | injected and attested |
| `pinchapoppapoff` | yes | yes | injected and attested |
| `hemustwhomust` | yes | yes | injected and attested |
| `quazzyverzing` | yes | yes | injected and attested |
| `wheywhingingly` | yes | yes | injected and attested |
| `config` | no | no | base-model intrusion |

So `durlbin to with. bloomingrund's and.` is four injected tokens in a collapsed frame, and `in config, and ibi all======== preempson inkeptive` is three injected tokens, a code identifier and a run of equals signs. Both are
retrieval. That is not a deflation of the reading: retrieval at 309 distinct entries is exactly what Section 12.1 reports as the P3 gain, and the Wake register is what retrieval of these forms sounds like.

Genuine invention is a separate and much smaller set. Filtering the generated types for forms in neither the lexicon, nor the corpus body, nor the English wordlist, and then removing decoder merge artefacts where the detokeniser
dropped a space (`forclassloader`, `theproc`, `peeweeip`, `tothandp` and about forty others) and foreign or code tokens (`heutigen`, `femmes`, `mondiale`, `icrosoft`), leaves roughly fifteen forms:

`blushmantlecommunicd`, `chantermaleaja`, `effectingunto`, `esquimeenal`, `exegiousor`, `imperfectibleal`, `infructuositiesis`, `knockdownède`, `merivatee`, `nexallybow`, `poachmistresson`, `silvestriousit`, `typusal`, `umpronouceable`, `vinegarthpered`.

That is about 0.6% of generated word tokens. It is a real rate and a small one, and the forms are weaker than the Wake's own: several are a suffix stacked onto an existing form rather than a semantic collision.

**The suffixes being stacked are the supervised ones.** `imperfectible` plus `-al`, `infructuosities` plus `-is`, `silvestrious` plus `-it`, `exegious` plus `-or`, `typus` plus `-al`. The bases carry `-ible`, `-ity` and `-ious`, which
are three of the 95 groups the morpheme loss supervises, and `-or` is adjacent to the supervised `-ory`. Four of roughly fifteen novel forms are a supervised suffix carrying a further one.

This is the only link in the whole document between the P3 objective and generated text, and it is suggestive rather than demonstrated. Four forms is not a result. The test that would make it one is mechanical and has not been
run: take the novel forms, resolve their base halves to token ids, and check whether those ids fall in the 1,890-row treated set at more than the 4.3% base rate. That is the same reverse-parse owed to the P2 coinages.

### 12.4 The textbook corpus is visible in the output

Thirty-three code-identifier intrusions across the ten samples: `ClassLoader` twice, `Register` twice, `MIT` twice, `config` twice, and `Proc`, `DIR`, `Mvc`, `IP`, `Dictionary`, `Text`, `Groups`, `apps`, `configuration`, `filters`,
`hook`, `shortcut`, `variant`, `Pub`, `Center`, `Complex`, `sessions`, `planner`, `classes`, `commands`, `guidance`, `structures`, `rankings`, `icrosoft` once each.

| temperature | code intrusions | non-Latin script runs |
|---|---|---|
| 0.5 | 0 | 0 |
| 0.7 | 1 | 0 |
| 0.9 (five samples) | 1, 3, 7, 3, 7 | 3, 3, 2, 6, 3 |
| 1.0 | 8 | 2 |
| 1.1 | 2 | 3 |
| 1.2 | 1 | 1 |

The distribution is not monotonic in temperature. It is near zero at the mode, peaks across 0.9 to 1.0, and falls again at 1.1 and 1.2 where the Wake lexicon is strongest. That gives three regimes rather than two: function-word collapse
at the mode, **base-model pretraining priors in the middle band**, and the injected register in the tail.

The middle band is the one the two-by-two was built to see. Where Mistral's priors would supply internet English, Phi's supply Java identifiers, Cyrillic, Greek and CJK fragments. This is the clearest generation-side evidence that the
pretraining corpus is doing work, and it is a cleaner signal than lexicon share because it cannot be produced by the injection at all.

The twenty-three non-Latin script runs are the same phenomenon and carry the same caveat: Phi-3.5 is multilingual and the Wake is multilingual, so a Cyrillic fragment is not by itself attributable to either.

### 12.5 A reconciliation failure, recorded

The recomputed P2 figures in Section 12.1 do not match the ones published in `ANALYSIS_PHI_P2.md`.

| | published | recomputed |
|---|---|---|
| word tokens | 2,349 | 2,636 |
| lexicon share | 10.60% | 16.46% |
| distinct lexicon entries | 173 | 173 |
| coinages | 115 | 132 |
| type/token ratio | 0.214 | 0.185 |
| top-10 share | 48.9% | 45.0% |

The distinct-entry count agrees exactly at 173, which indicates the sample set is the right one and the parse is not missing text. Everything that depends on the token denominator disagrees, and the disagreements run in opposite
directions, so this is a tokenisation difference and not a contamination of the parse. Contamination with ordinary prose would lower lexicon share, and the recomputed share is higher.

Until it is resolved, **the P2-to-P3 comparison should be read only off the recomputed column**, which puts both phases through one code path. The type-count and n-gram results are unaffected because they do not use the
denominator. The resolution is to run the original P2 battery script over both sample sets.

### 12.6 What generation establishes

That P3 roughly doubled the variety of injected vocabulary reaching the output, 173 distinct entries to 309, and brought the type/token ratio from 0.185 to 0.267 against the corpus's 0.262, on a flat lexicon rate.

That it did not improve the syntax. Top-10 share moved 45.0% to 43.8% against a corpus figure of 22.6%, and at temperature 0.5 the output is more collapsed than P2's was.

That there is still no memorisation. Zero shared 4-grams, longest shared span three words, and all 63 distinct shared 3-grams are function-word sequences.

That the register remains in the tail, with lexicon share correlating with temperature at +0.843 and top-10 share at -0.865.

That the forms worth quoting are retrieved rather than invented, that genuine invention runs at roughly 0.6% of tokens, and that four of the fifteen novel forms stack a supervised suffix.

That Phi's pretraining corpus is directly visible in the middle temperature band as code identifiers, which is a generation-side signal for the two-by-two that does not depend on the injection at all.

### 12.7 lexical-variety gain 

Whether the lexical-variety gain is attributable to P3 rather than to the difference between a step-800 P2 checkpoint and a step-350 P3 continuation of it. The control is P2 generation from the same prompts under the same seed,
which has not been run.

Whether the novel forms are built from treated rows. Section 12.3 names the check.

Whether 0.6% invention is above or below what the base model would produce from a Wake prompt with no injection at all. There is no such baseline for this arm.

And whether any of this connects to the 5.4 sigma geometric result in Section 4. The honest position is that nothing here demonstrates it. A 0.89 degree mean rotation of 4.3% of the Wake rows is not obviously the cause of a 79% rise in
lexical variety, and Section 8 is the standing reason for caution: four geometric instruments could not see the change either.

## 13. Reproduce

Artifacts on Drive under `wake2vec_phi35_p3_morpheme_strong/`:

| file | contents |
|---|---|
| `final/embeddings.pt` | full (76511, 3072) bf16 matrix |
| `final/adapter_model.safetensors` | P3 LoRA adapter |
| `embeddings_pre_p3.pt` | pre-training reference, written once |
| `loss_components.json` | the `[LOSS]` series |
| `full_checkpoints/step_XXXX/embeddings.pt` | Wake rows at each of 14 saves |
| `p3_phi35_summary.json` | this analysis, minus the `loss` block |
| `p3_phi35_morph_trajectory.json` | Section 5's series |
| `p3_phi35_loss_curves.png` | Section 3 |
| `p3_phi35_analysis.png` | Section 8 |

Analysis is re-runnable in a fresh session from `CELL_RESUME_ANALYSIS_P3.py`, which documents the run order and the two silent traps: Cell 6 loads the P2 adapter rather than the P3 one, and Cell 9 ends by resetting `loss_log`.
