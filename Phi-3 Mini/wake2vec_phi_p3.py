# -*- coding: utf-8 -*-
"""Wake2Vec Phase 3: Morpheme-Compositional Alignment (Phi-3.5-mini), Strong Lambdas

# Wake2Vec Phase 3: Morpheme-Compositional Alignment, Strong Lambdas

**Model:** microsoft/Phi-3.5-mini-instruct (4-bit quantized)
**Hardware:** Google Colab T4 GPU + CPU offload
**Source:** Phi P2 best-val (step 800, val 8.346755), SPLIT across two paths:
  - LoRA adapter + tokenizer from wake2vec_phi35_p2_lora/full_checkpoints/step_0800
  - Embeddings from wake2vec_phi35_p2_lora/embeddings_frozen.pt 

This is the second arm of the 2x2. Phi-3.5-mini and Mistral-7B-v0.3 are matched
on vocabulary order (32,064 against 32,768), Wake share (58%), initialisation
(spherical 1.5x), family and cadence, and differ only in pretraining data:
filtered textbook against web. Mistral P3 is complete. Under the corrected
cosine morpheme loss it was the first run in the project to move geometry:

    L_morpheme        0.6700 -> 0.5811   (monotone descent)
    excess over chance  +0.0458 -> +0.1165
    L_device            flat 0.17-0.22   (the device null, unbroken)

Phi is the matched arm, so this run settles which half of that result belongs to
the objective and which to the corpus:

- Phi's L_morpheme ALSO descends: the effect is independent of pretraining
  data. The corrected loss moves compositional geometry wherever it is applied,
  and the 2x2 holds the corpus constant while the objective does the work.
- Phi's L_morpheme does NOT descend: the Mistral result is corpus-dependent.
  Mistral is the only model in the lineup that entered P3 below the 0.998
  isotropy attractor (Wake isotropy 0.995, new-new cosine 0.0528), i.e. the only
  one carrying pre-existing structure for the loss to amplify. Phi's P1 is the
  opposite extreme: 3000 steps of training loss falling into the low 9s against
  a held-out wall at ~12.28, a global val minimum at the shallow step-300 point,
  so its embeddings encode almost no generalising Wake structure. If the loss
  cannot move a region with no structure in it, the loss amplifies structure
  rather than manufacturing it, which is a mechanistic claim and the stronger
  reading.

## Phi-specific handling 

1. **Fused projections -> different LoRA targets.** Phi-3 fuses q/k/v into a
   single `qkv_proj` and gate/up into `gate_up_proj`. Mistral P3 targets
   `q_proj,k_proj,v_proj,gate_proj,up_proj,down_proj`; those module names don't
   exist on Phi and PEFT raises "target modules not found". The faithful
   translation is `["qkv_proj", "gate_up_proj", "down_proj"]`, which is exactly
   what Phi P2's adapter_config.json records, so the adapter loads.
2. **SEQ_LEN is 512, not Mistral's 256.** Phi P1 and P2 both ran at 512, so the
   90/10 split at seed 42 reproduces the same val block set only at 512.
   Copying Mistral's 256 would silently give this run a different held-out set
   and make its LM loss incomparable to Phi's own P1 and P2 curves. This is the
   single easiest way to ruin the run and it would not raise.
3. **The 53 rows between 32,011 and 32,064 are injected Wake tokens, not
   padding, and they have never trained.** Phi's own tokenizer ends at 32,011
   (32,000 BPE entries plus 11 specials at 32000-32010) while the embedding
   matrix is padded to 32,064. P1 injected 44,500 Wake tokens into that
   tokenizer, so the first 53 of them landed in the padded rows 32011-32063 and
   the remaining 44,447 above 32,064. P1 then anchored BASE_VOCAB and the
   gradient mask at 32,064, which put those 53 inside the FROZEN block. They
   still hold their spherical 1.5x initialisation, in P1, in P2, and in this
   run. Read off the injected tokenizer (2026-11-29), they are:

     paupulation generations introduce faineants tricareme deathfete grandmere
     primamere brofesor andree's paillete tenebres angele's choquees traverse
     arrivees fraiches WILLINGDONE EARWICKER LIPOLEUMS HONUPHRIUS PRANKQUEAN
     GRACEHOPER brinabride forenenst lucalizod schwrites MAGRAVIUS lipoleum
     KEKKEK KOAX nuee gue fue BREKKEK acutely deltoid facessa angeles maitres
     brisees piqued change l'epee altola puiree break profe fac'e punct sales
     helos neant   (diacritics stripped in this comment; the tokenizer has them)

   That is not a neutral 53. It includes HCE's own name, the Prankquean, the
   Gracehoper, the Museyroom's Lipoleums, Willingdone, the Honuphrius and
   Magravius of the legal parody, Lucalizod, and the whole frog chorus of the
   Ondt and the Gracehoper. Some of the most load-bearing proper nouns in the
   lexicon are the ones the Phi arm has never learned.

   Keep BASE_VOCAB = 32064 anyway. Moving the boundary to 32,011 would make this
   run's embedding indices disagree with every P1 and P2 artifact, train to
   completion, and misalign the injected block silently.

## Loss

  L_total = L_lm + 1.0 * L_morpheme + 2.0 * L_device
            + 0.05 * L_repulsion + 0.01 * L_norm

LAMBDA_MORPH is 1.0 because the loss is the scale-free cosine form. The legacy
value of 50.0 belongs to "sqdev", an unnormalised squared deviation whose value
tracks embedding norm rather than compositional structure; under it the morpheme
term was ~0.001% of the objective and the null was arithmetic. 

## Colab 2026 compatibility
- Triton shim for bnb / triton 3.x
- Targeted warnings filter for the AttentionMaskConverter FutureWarning

## envi"""

import os, sys, types
os.environ["TRANSFORMERS_NO_TORCHAO"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# triton shim 
fake_perf = types.ModuleType('triton.ops.matmul_perf_model')
fake_perf.early_config_prune = lambda *a, **k: []
fake_perf.estimate_matmul_time = lambda *a, **k: 0
sys.modules['triton.ops'] = types.ModuleType('triton.ops')
sys.modules['triton.ops.matmul_perf_model'] = fake_perf

import warnings
warnings.filterwarnings("ignore", message=r"The attention mask API under",
                        category=FutureWarning)

# !pip install --no-cache-dir \
#     torch==2.9.0+cu126 torchvision==0.24.0+cu126 torchaudio==2.9.0+cu126 \
#     --index-url https://download.pytorch.org/whl/cu126

# !pip install -q --no-cache-dir \
#     "bitsandbytes>=0.46.1" \
#     transformers>=4.45.2 \
#     accelerate==1.12.0 \
#     peft==0.18.1 \
#     scikit-learn

import torch, gc
print("envi")
print(f"torch: {torch.__version__} | cuda: {torch.version.cuda}")
try:
    import bitsandbytes as bnb_lib
    print(f"bitsandbytes: {bnb_lib.__version__}")
except ImportError:
    print("bitsandbytes: NOT INSTALLED")
import transformers, accelerate, peft
print(f"transformers: {transformers.__version__}")
print(f"accelerate: {accelerate.__version__}")
print(f"peft: {peft.__version__}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print("=" * 60)

torch.cuda.empty_cache()
gc.collect()

from google.colab import drive
drive.mount('/content/drive')

from huggingface_hub import login
login()

"""## config"""

from pathlib import Path
import json

# P3 source: Phi P2 best-val (step 800, val 8.346755)
P2_RUN = Path("/content/drive/MyDrive/wake2vec_phi35_p2_lora")
ADAPTER_SOURCE = P2_RUN / "full_checkpoints" / "step_0800"   # LoRA adapter + tokenizer
EMB_SOURCE = P2_RUN / "embeddings_frozen.pt"                 # frozen P1 embeddings (saved once)

# P3 output paths 
RUN_DIR = Path("/content/drive/MyDrive/wake2vec_phi35_p3_morpheme_strong")
LOCAL_RUN = Path("/content/runs/wake2vec_phi35_p3_morpheme_strong")
SENTRY = RUN_DIR / "sentry_backups"
EMB_SNAPS = RUN_DIR / "emb_snaps"
FULL_CHECKPOINTS = RUN_DIR / "full_checkpoints"

PRE_SNAPSHOT = RUN_DIR / "embeddings_pre_p3.pt"
FORCE_NEW_PRE_SNAPSHOT = False   # True ONLY to deliberately replace it

for d in [RUN_DIR, LOCAL_RUN, SENTRY, EMB_SNAPS, FULL_CHECKPOINTS]:
    d.mkdir(parents=True, exist_ok=True)

# model 
MODEL_NAME = "microsoft/Phi-3.5-mini-instruct"
FW_TEXT = "/content/FW_TEXT.txt"
MORPHEME_JSONL = "/content/wake_embedding_groups.jsonl"
DEVICE_JSONL = "/content/device_groups.jsonl"

# training hyperparameters
MAX_STEPS = 1000
LR = 2e-5                  # halved from P2
WARMUP_RATIO = 0.10
WEIGHT_DECAY = 0.01
BATCH_SIZE = 1            
GRAD_ACCUM = 16           # effective batch 16
SEQ_LEN = 512             
SAVE_STEPS = 100
EMB_SNAP_STEPS = 100      # Wake-row snapshots
LOG_STEPS = 50            
EVAL_STEPS = 100          

# LoRA 
LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
LORA_TARGETS = ["qkv_proj", "gate_up_proj", "down_proj"]

# vocabulary boundaries 
BASE_VOCAB = 32064
BASE_MODEL_VOCAB = 32011
N_FROZEN_WAKE = BASE_VOCAB - BASE_MODEL_VOCAB   # 53

# morpheme loss formulation 
MORPH_LOSS_MODE = "cosine"

# strip-group exclusion 
MORPH_EXCLUDE_STRIP = True
STRIP_MORPHEMES = {"-s", "-ed", "-y", "-ing", "-er", "-ly", "-on", "-'s", "-a", "co-"}

# movable-pairs-only 
MORPH_MOVABLE_ONLY = True

# loss weights 
LAMBDA_MORPH = 1.0 if MORPH_LOSS_MODE == "cosine" else 50.0
LAMBDA_DEVICE = 2.0         # offensive, shapes device clusters
LAMBDA_REPULSION = 0.05     
LAMBDA_NORM = 0.01          
REPULSION_THRESHOLD = 0.95
REPULSION_PAIRS = 100

# morpheme loss config
MIN_GROUP_SIZE = 3

# device loss config 
DEVICE_TRIPLETS = 64
DEVICE_MARGIN = 0.2

# early stopping 
EARLY_STOP_PATIENCE = 6

# resume 
RESUME_FROM = None
# RESUME_FROM = SENTRY / "checkpoint-200"

# sentry rotation 
SENTRY_KEEP = 3

print("WAKE2VEC PHASE 3: PHI-3.5-MINI MORPHEME-COMPOSITIONAL ALIGNMENT CONFIG")
print(f"  Adapter source: {ADAPTER_SOURCE}")
print(f"  Embedding source: {EMB_SOURCE}")
print(f"  Output: {RUN_DIR}")
print(f"  Steps: {MAX_STEPS}")
print(f"  LR: {LR}")
print(f"  Batch: {BATCH_SIZE} x {GRAD_ACCUM} = {BATCH_SIZE * GRAD_ACCUM}")
print(f"  SEQ_LEN: {SEQ_LEN}  (matches Phi P1/P2; Mistral P3 ran 256)")
print(f"  LoRA rank: {LORA_RANK}, targets: {LORA_TARGETS}")
print(f"  Freeze boundary: {BASE_VOCAB} | Phi's own tokenizer ends at {BASE_MODEL_VOCAB}")
print(f"    => {N_FROZEN_WAKE} injected Wake rows sit below the boundary and never train")
print(f"  Morph loss mode: {MORPH_LOSS_MODE}"
      + ("  (scale-free cosine; lambda calibrated for it)"
         if MORPH_LOSS_MODE == "cosine" else "  (LEGACY squared-deviation, scale-dependent)"))
print(f"  Strip exclusion: {MORPH_EXCLUDE_STRIP}"
      + ("  (10 chance-level groups dropped)" if MORPH_EXCLUDE_STRIP else "  (all groups retained)"))
print(f"  Movable-only: {MORPH_MOVABLE_ONLY}"
      + ("  (frozen base-vocab-only pairs dropped)"
         if MORPH_MOVABLE_ONLY else "  (frozen pairs retained, they contribute no gradient)"))
print(f"  Loss weights: morph={LAMBDA_MORPH}, device={LAMBDA_DEVICE}, "
      f"repulsion={LAMBDA_REPULSION}, norm={LAMBDA_NORM}")
print(f"  Morpheme data: {MORPHEME_JSONL}")
print(f"  Device data: {DEVICE_JSONL}")
print(f"  Min group size: {MIN_GROUP_SIZE}")
print(f"  Early stopping: patience {EARLY_STOP_PATIENCE} (composite eval_loss)")
print(f"  Embeddings: Wake rows UNFROZEN, base rows FROZEN (gradient masked)")
print(f"  trust_remote_code: NOT SET (see docstring point 5)")
