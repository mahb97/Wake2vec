# Pythia 14b Phase 2 script 

"""P1 trained the embedding rows and nothing else, under a gradient mask. P2
freezes those rows completely and trains LoRA adapters on the attention and
MLP projections instead. The model learns to *use* the Wake embeddings rather
than to move them further. This is the arrow in mu p -> UP: P1 laid the
micro-units down, P2 routes them.

The frozen-embedding claim is not taken on trust. The control runs immediately
after training and BEFORE any final export, compares against the immutable
launch reference row by row, and raises rather than printing, so a model whose
embedding moved cannot be published.

## Why step 800 and not step 3000

By the best-val-source convention used by every other P2 in the lineup (lowest
validation loss = least overfit = best-generalising embeddings), the Pythia P1
source is step 800. Measured:

| P1 step | val loss | Wake-row L2 drift | mean cosine to init | angle | share of final L2 |
|---|---|---|---|---|---|
| 800  | 10.310102 | 0.2775 | 0.95956 | 16.35 deg | 79.6% |
| 3000 | 10.502310 | 0.3488 | 0.936339 | 20.55 deg | 100% |

# envi"""

import os
os.environ["TRANSFORMERS_NO_TORCHAO"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Triton shim: bnb 0.45.x imports triton.ops.matmul_perf_model, removed in triton 3.x. Harmless if bnb >= 0.46.1 already handles it.
import types, sys
_fake = types.ModuleType("triton.ops")
_perf = types.ModuleType("triton.ops.matmul_perf_model")
_perf.early_config_prune = lambda *a, **k: []
_perf.estimate_matmul_time = lambda *a, **k: 0
_fake.matmul_perf_model = _perf
sys.modules.setdefault("triton.ops", _fake)
sys.modules.setdefault("triton.ops.matmul_perf_model", _perf)

import torch, gc

print(f"torch: {torch.__version__} | cuda: {torch.version.cuda}")
try:
    import bitsandbytes as _bnb
    print(f"bitsandbytes: {_bnb.__version__}")
except ImportError as _e:
    raise RuntimeError(
        "bitsandbytes is not installed; 4-bit loading in would fail "
        "after the Drive mount and the HF login. Run: pip install -U "
        "bitsandbytes") from _e
import transformers, accelerate, peft
print(f"transformers: {transformers.__version__}")
print(f"accelerate: {accelerate.__version__}")
print(f"peft: {peft.__version__}")

import inspect as _inspect
try:
    _save_params = set(_inspect.signature(transformers.Trainer._save).parameters)
    _missing_params = {"output_dir", "state_dict"} - _save_params
    if _missing_params:
        print(f"  WARNING: Trainer._save no longer takes {_missing_params}.")
        print("     The _save override must be re-derived against")
        print("     this transformers version before training.")
    else:
        print("  Trainer._save signature: compatible with the override")
except Exception as _e:
    print(f"  WARNING: could not inspect Trainer._save ({_e}).")

if not torch.cuda.is_available():
    raise RuntimeError("This configuration requires CUDA.")
_CC = torch.cuda.get_device_capability(0)
print(f"GPU: {torch.cuda.get_device_name(0)} (compute capability {_CC[0]}.{_CC[1]})")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
if _CC[0] < 8:
    print("  NOTE: this device has no native bf16 tensor cores. bf16 is")
    print("  emulated here and is slower than fp16 would be. It is kept")
    print("  deliberately: P1 ran 3000 steps in bf16 on this hardware and the")
    print("  whole lineup is bf16. Switching would break the comparison.")

torch.cuda.empty_cache()
gc.collect()

from google.colab import drive
drive.mount("/content/drive")

from huggingface_hub import login
login()

"""## Config"""

import json, time, shutil, math, hashlib
from pathlib import Path

# Model 
MODEL_NAME = "EleutherAI/pythia-1.4b"

# P1 source 
P1_RUN = Path("/content/drive/MyDrive/wake2vec_pythia14b_p1")
P1_STEP = 800

# Data
FW_TEXT = "/content/FW_TEXT.txt"
WAKE_LEXICON = "/content/wake_lexicon.txt"

# Outputs
RUN_DIR = Path("/content/drive/MyDrive/wake2vec_pythia14b_p2_lora")
LOCAL_RUN = Path("/content/runs/wake2vec_pythia14b_p2_lora")
SENTRY = RUN_DIR / "sentry_backups"
FULL_CHECKPOINTS = RUN_DIR / "full_checkpoints"
TRAINER_STATES = RUN_DIR / "trainer_states"

for d in [RUN_DIR, LOCAL_RUN, SENTRY, FULL_CHECKPOINTS, TRAINER_STATES]:
    d.mkdir(parents=True, exist_ok=True)

# training hyperparams 
MAX_STEPS = 3000
LR = 2e-5                  
WARMUP_RATIO = 0.10
WEIGHT_DECAY = 0.01
BATCH_SIZE = 1
GRAD_ACCUM = 16             # effective batch 16
SEQ_LEN = 512              
SAVE_STEPS = 50             
LOG_STEPS = 50            
EVAL_STEPS = 100            
USE_BF16 = True            
GRAD_CKPT = True          

# architecture handling 
TIE_OUTPUT_HEAD = True      
LORA_TARGETS = ["query_key_value", "dense_h_to_4h", "dense_4h_to_h"]
LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
EXPECTED_MODULES_PER_TARGET = 24       # one per layer
EXPECTED_TRAINABLE_SCALARS = 5_505_024
SAVE_TOTAL_LIMIT = None

# resume 
RESUME_FROM = None
# RESUME_FROM = SENTRY / "checkpoint-200"

# expected boundary values
EXPECTED_VOCAB_BEFORE = 50277
EXPECTED_TOTAL_VOCAB = 94669
EXPECTED_NUM_ADDED = 44392
EXPECTED_HIDDEN = 2048
EXPECTED_MATRIX_ROWS_BEFORE = 50304

IS_RESUME = RESUME_FROM is not None

print("WAKE2VEC P2: PYTHIA-1.4B LoRA CONFIG")
print(f"  Model:            {MODEL_NAME}")
print(f"  P1 run:           {P1_RUN}")
print(f"  P1 step:          {P1_STEP if P1_STEP is not None else 'final'}")
print(f"  Output:           {RUN_DIR}")
print(f"  Steps:            {MAX_STEPS} | LR {LR} | warmup {int(MAX_STEPS * WARMUP_RATIO)}")
print(f"  Batch:            {BATCH_SIZE} x {GRAD_ACCUM} = {BATCH_SIZE * GRAD_ACCUM}")
print(f"  Seq len:          {SEQ_LEN}")
print(f"  Save / eval:      every {SAVE_STEPS} / {EVAL_STEPS} steps (fresh-run values)")
print(f"  Retention:        NONE, every checkpoint kept")
print(f"  LoRA:             r={LORA_RANK} alpha={LORA_ALPHA} targets={LORA_TARGETS}")
print(f"  Tie output head:  {TIE_OUTPUT_HEAD} (must match P1)")
print(f"  Embeddings:       FROZEN, loaded from P1, written once")
print(f"  Resume:           {RESUME_FROM}")

# validate resume source
if IS_RESUME and not Path(RESUME_FROM).is_dir():
    raise FileNotFoundError(
        f"RESUME_FROM is set but does not exist: {RESUME_FROM}. Refusing to "
        f"start fresh training under a resume configuration. Set "
        f"RESUME_FROM = None for a deliberate fresh run.")

# get P1 state (tokenizer, boundary, embedding matrix)

from transformers import AutoTokenizer

P1_FINAL = P1_RUN / "final"
if not P1_RUN.exists():
    raise FileNotFoundError(f"P1 run not found: {P1_RUN}")
if not P1_FINAL.exists():
    raise FileNotFoundError(f"P1 final/ not found: {P1_FINAL}")

# boundary metadata, derived in P1
_bj, _bj_path = None, None
for _c in (P1_FINAL / "vocab_boundary.json", P1_RUN / "vocab_boundary.json"):
    if _c.exists():
        _bj, _bj_path = json.loads(_c.read_text()), _c
        print(f"Boundary metadata: {_c}")
        break
if _bj is None:
    raise FileNotFoundError(
        f"No vocab_boundary.json in {P1_FINAL} or {P1_RUN}."
        f"Cell 6 and again at the final save; without it the Wake block ")


def _require_int(d, key):
    v = d.get(key)
    if not isinstance(v, int) or isinstance(v, bool):
        raise ValueError(
            f"{_bj_path}: {key!r} is {v!r} ({type(v).__name__}), expected int.")
    return v


VOCAB_BEFORE = _require_int(_bj, "vocab_before")
TOTAL_VOCAB = _require_int(_bj, "total_vocab")
NUM_ADDED = _require_int(_bj, "num_added")
HIDDEN = _require_int(_bj, "hidden")
MATRIX_ROWS_BEFORE = _require_int(_bj, "matrix_rows_before")
PAD_ROWS = _require_int(_bj, "padding_rows_reused")

print("VOCABULARY BOUNDARY (from P1)")
print(f"  tokenizer length before injection : {VOCAB_BEFORE}")
print(f"  embedding matrix rows before      : {MATRIX_ROWS_BEFORE}")
print(f"  padding rows reused by Wake tokens: {PAD_ROWS}")
print(f"  Wake tokens injected              : {NUM_ADDED}")
print(f"  total vocabulary                  : {TOTAL_VOCAB}")
print(f"  hidden                            : {HIDDEN}")

# boundary equations
if VOCAB_BEFORE + NUM_ADDED != TOTAL_VOCAB:
    raise ValueError(
        f"boundary does not close: {VOCAB_BEFORE} + {NUM_ADDED} != {TOTAL_VOCAB}")
if PAD_ROWS != MATRIX_ROWS_BEFORE - VOCAB_BEFORE:
    raise ValueError(
        f"padding_rows_reused is {PAD_ROWS} but matrix_rows_before - "
        f"vocab_before is {MATRIX_ROWS_BEFORE - VOCAB_BEFORE}")
if not 0 <= PAD_ROWS <= NUM_ADDED:
    raise ValueError(f"padding_rows_reused {PAD_ROWS} out of range")
for _name, _got, _want in [
    ("vocab_before", VOCAB_BEFORE, EXPECTED_VOCAB_BEFORE),
    ("total_vocab", TOTAL_VOCAB, EXPECTED_TOTAL_VOCAB),
    ("num_added", NUM_ADDED, EXPECTED_NUM_ADDED),
    ("hidden", HIDDEN, EXPECTED_HIDDEN),
    ("matrix_rows_before", MATRIX_ROWS_BEFORE, EXPECTED_MATRIX_ROWS_BEFORE),
]:
    if _got != _want:
        print(f"  >> NOTE: {_name} is {_got}, expected {_want}. The derived "
              f"value is used; record this in the devlog.")

# P1 must have recorded an explicit tied head
if _bj.get("tie_output_head") is not True:
    raise ValueError(
        f"{_bj_path}: tie_output_head is {_bj.get('tie_output_head')!r}, not "
        f"the boolean true. P1 decision 2 requires the manually tied head, and "
        f"P2 must not infer it. Record independent evidence or mark unknown.")
if not TIE_OUTPUT_HEAD:
    raise RuntimeError("TIE_OUTPUT_HEAD=False is not a supported P2 path; P1 "
                       "trained tied. See header point 2.")

# tokenizer 
print("Loading P1 tokenizer...")
tok = AutoTokenizer.from_pretrained(str(P1_FINAL), use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
print(f"  len(tok): {len(tok)}")
if len(tok) != TOTAL_VOCAB:
    raise ValueError(f"tokenizer is {len(tok)} tokens, boundary says {TOTAL_VOCAB}")
print("  NOTE: equal length does not establish an identical id mapping.")

# P1 optimiser evidence for the reconstruction 
_p1_wd = None
for _c in (P1_FINAL / "p1_summary.json", P1_RUN / "p1_summary.json",
           P1_FINAL / "vocab_boundary.json"):
    if _c.exists():
        _o = json.loads(_c.read_text())
        _p1_wd = _o.get("weight_decay", _o.get("training", {}).get("weight_decay"))
        if _p1_wd is not None:
            print(f"P1 weight_decay = {_p1_wd} (from {_c.name})")
            break
if _p1_wd is None:
    print("P1 weight_decay: not recorded in the P1 JSON.")
elif float(_p1_wd) != 0.0:
    raise RuntimeError(
        f"P1 ran with weight_decay = {_p1_wd}. Decoupled AdamW decay then moved "
        f"the masked base rows, so embeddings_pre.pt plus Wake rows does NOT "
        f"reconstruct a mid-run matrix.")

# embedding matrix 
_pre_path = P1_RUN / "embeddings_pre.pt"


def _load_rows_or_full(path):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and "wake_rows" in obj:
        rows, full, step = obj["wake_rows"], None, obj.get("step")
    else:
        step = None
        if obj.shape[0] == TOTAL_VOCAB:
            full = obj
            rows = obj[VOCAB_BEFORE:TOTAL_VOCAB]
        else:
            full, rows = None, obj
    if tuple(rows.shape) != (NUM_ADDED, HIDDEN):
        raise RuntimeError(
            f"{path}: wake rows are {tuple(rows.shape)}, expected "
            f"{(NUM_ADDED, HIDDEN)}")
    print(f"  {path.name}: stored dtype {rows.dtype}"
          f"{' (full matrix)' if full is not None else ''}")
    return rows.float(), (None if full is None else full.float()), step


def _reconstruct(rows):
    if not _pre_path.exists():
        raise FileNotFoundError(
            f"{_pre_path} is required to reconstruct a mid-run matrix from "
            f"Wake rows. Without it, only final/embeddings.pt can be used: "
            f"set P1_STEP = None.")
    E = torch.load(_pre_path, map_location="cpu").float().clone()
    if tuple(E.shape) != (TOTAL_VOCAB, HIDDEN):
        raise RuntimeError(
            f"{_pre_path}: shape {tuple(E.shape)}, expected {(TOTAL_VOCAB, HIDDEN)}")
    E[VOCAB_BEFORE:TOTAL_VOCAB] = rows
    return E


embed_weights, _route, P1_STEP_RESOLVED = None, None, None
if P1_STEP is None:
    _full_path = P1_FINAL / "embeddings.pt"
    if not _full_path.exists():
        raise FileNotFoundError(f"P1 final embeddings not found: {_full_path}")
    embed_weights = torch.load(_full_path, map_location="cpu").float()
    _ts = P1_FINAL / "training_state.pt"
    if _ts.exists():
        try:
            P1_STEP_RESOLVED = int(torch.load(_ts, map_location="cpu")["global_step"])
        except Exception:
            P1_STEP_RESOLVED = None
    _route = (f"final/embeddings.pt (P1 step "
              f"{P1_STEP_RESOLVED if P1_STEP_RESOLVED is not None else 'final, unrecorded'})")
else:
    P1_STEP_RESOLVED = int(P1_STEP)
    _snap = P1_RUN / "emb_snaps" / f"wake_step{P1_STEP:05d}.pt"
    _ckpt = P1_RUN / "full_checkpoints" / f"step_{P1_STEP:04d}" / "wake_rows.pt"
    _sent = P1_RUN / "sentry_backups" / f"checkpoint-{P1_STEP}" / "wake_rows.pt"
    for _p, _label in ((_snap, "emb_snaps"), (_ckpt, "full_checkpoints"),
                       (_sent, "sentry_backups")):
        if _p.exists():
            _rows, _full, _recorded = _load_rows_or_full(_p)
            if _recorded is not None and int(_recorded) != int(P1_STEP):
                raise RuntimeError(f"{_p} records step {_recorded}, not {P1_STEP}.")
            if _full is not None:
                embed_weights = _full
                _route = f"{_label}/{_p.name} (full matrix, own base rows kept)"
            else:
                embed_weights = _reconstruct(_rows)
                _route = f"{_label}/{_p.name} + embeddings_pre.pt (step {P1_STEP})"
            del _rows, _full
            break
    if embed_weights is None:
        raise FileNotFoundError(
            f"No Wake rows for step {P1_STEP}. Looked for:\n"
            f"  {_snap}\n  {_ckpt}\n  {_sent}\n"
            f"P1 ran with KEEP_EVERY = 500, so full_checkpoints/step_"
            f"{P1_STEP:04d} may have been pruned; emb_snaps was not pruned "
            f"(PRUNE_EMB_SNAPS = False) and is the expected route. List "
            f"{P1_RUN / 'emb_snaps'} to see which steps survive, or set "
            f"P1_STEP = None to use final/.")

if tuple(embed_weights.shape) != (TOTAL_VOCAB, HIDDEN):
    raise RuntimeError(
        f"loaded matrix {tuple(embed_weights.shape)} != {(TOTAL_VOCAB, HIDDEN)}")
if not torch.isfinite(embed_weights).all():
    _bad = (~torch.isfinite(embed_weights)).any(dim=1).nonzero().flatten()[:10]
    raise ValueError(f"P1 embeddings contain non-finite values; first rows {_bad.tolist()}")

P1_EMB_SHA = hashlib.sha256(embed_weights.numpy().tobytes()).hexdigest()
_wake = embed_weights[VOCAB_BEFORE:TOTAL_VOCAB]
_base = embed_weights[:VOCAB_BEFORE]
print("P1 EMBEDDINGS LOADED")
print(f"  route:  {_route}")
print(f"  shape:  {tuple(embed_weights.shape)} dtype {embed_weights.dtype}")
print(f"  sha256: {P1_EMB_SHA[:32]}...")
print(f"  base rows   mean norm {_base.norm(dim=1).mean():.4f}")
print(f"  Wake rows   mean norm {_wake.norm(dim=1).mean():.4f}")
print(f"  zero-norm rows: {(embed_weights.norm(dim=1) == 0).sum().item()}")
del _wake, _base
