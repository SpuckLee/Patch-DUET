# Patch-DUET

## Architecture

Patch-DUET is a dual-branch classifier for multichannel heartbeat time series.

- DUET+ backbone: multi-scale temporal stem, DUET temporal mixture-of-experts
  extractor, Mahalanobis-masked channel Transformer, spatial grid mixer, and
  attentive statistics pooling.
- Patch morphology branch: PatchTST-style depthwise temporal patch convolutions
  with default patch sizes 25, 50, and 100.
- Fusion head: concatenates the DUET+ feature and patch feature, then applies a
  linear classifier.

Default input shape is `[batch, time, channels] = [B, 800, 36]`.

## Quick Start

```bash
pip install -r requirements.txt
python examples/smoke_test.py
```

Expected output includes tensor shapes similar to:

```text
input:    (2, 800, 36)
logits:   (2, 3)
features: (2, 128)
```

## Usage

```python
import torch
from patch_duet import PatchDUETClassifier, PatchDUETConfig

config = PatchDUETConfig(seq_len=800, enc_in=36, d_model=64)
model = PatchDUETClassifier(config, num_classes=3)

x = torch.randn(8, 800, 36)
logits, aux_loss = model(x)
```
