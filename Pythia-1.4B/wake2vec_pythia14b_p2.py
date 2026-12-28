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

# config
