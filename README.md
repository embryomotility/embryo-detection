# embryo-detection
<<<<<<< HEAD
Automated detection and mask generation for C. elegans embryos. 
=======

Mask R-CNN training pipeline for embryo instance segmentation.

Extracted from [somenets](https://github.com/cabrittin/somenets) with full git history preserved.

## Structure

```
scripts/
  objectdetector_maskrcnn.py   # training entrypoint
embryo_detection/
  cfg_parse.py                 # .ini config parsing
  pretrained.py                # Mask R-CNN model builder
  dataloader/
    data_ptrs.py               # DPtrPath dataset helper
detection/
  engine.py                    # PLACEHOLDER -- see below
```

## Setup

```bash
pip install -r requirements.txt
```

### detection package (manual step required)

detection/engine.py is a placeholder. Download the reference detection scripts from PyTorch Vision
matching torchvision 0.21.0:

  https://github.com/pytorch/vision/tree/v0.21.0/references/detection

Copy engine.py, utils.py, coco_utils.py, coco_eval.py, and transforms.py into detection/.

## Usage

```bash
python scripts/objectdetector_maskrcnn.py train path/to/config.ini
```
>>>>>>> origin/history
