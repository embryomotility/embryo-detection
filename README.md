# embryo-detection

Mask R-CNN pipeline for automated detection and instance segmentation of *C. elegans* embryos.

## Installation

**Inference only:**
```bash
pip install .
```

**Training:**
```bash
pip install ".[train]"
```

## Inference

```python
from embryo_detection import EmbryoDetector

detector = EmbryoDetector("path/to/weights.pth")
boxes, masks, scores = detector(image)  # image: numpy array (H, W) or (C, H, W)
```

`boxes` — `(N, 4)` float32 array, XYXY format
`masks` — `(N, H, W)` uint8 array
`scores` — `(N,)` float32 array

The confidence threshold defaults to `0.5` and can be changed via `EmbryoDetector(..., threshold=0.7)`.

## Training

1. Create a config file (see `data/config.ini` for an example):

```ini
[structure]
root=/path/to/data
train_x=${root}/train_x
train_y=${root}/train_y
test_x=${root}/test_x
test_y=${root}/test_y
model=${root}/model

[description]
num_classes=2

[archive]
model=${structure:model}/model_weights.pth
```

2. Run training:

```bash
python scripts/objectdetector_maskrcnn.py train path/to/config.ini
```

3. Visualize a training sample:

```bash
python scripts/objectdetector_maskrcnn.py viz path/to/config.ini
```

## Package structure

```
embryo_detection/
  __init__.py          # exports EmbryoDetector
  detector.py          # EmbryoDetector inference class
  model.py             # Mask R-CNN architecture
  pretrained.py        # model builder (used by training scripts)
  cfg_parse.py         # .ini config parsing
  dataloader/
    data_ptrs.py       # DPtrPath dataset helper
  _training/           # training-only code (torchvision reference scripts)
    engine.py
    coco_eval.py
    coco_utils.py
    transforms.py
    utils.py
scripts/
  objectdetector_maskrcnn.py   # training entrypoint
```
