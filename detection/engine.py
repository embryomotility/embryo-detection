# PLACEHOLDER — this file must be sourced manually.
#
# `detection.engine` is NOT part of the somenets monorepo.
# It comes from the PyTorch Vision detection reference implementation:
#
#   https://github.com/pytorch/vision/tree/main/references/detection
#
# To resolve:
#   1. Download the following files from that directory into detection/:
#        engine.py
#        utils.py
#        coco_utils.py
#        coco_eval.py
#        transforms.py
#   2. Add an empty detection/__init__.py
#   3. Re-run: python scripts/objectdetector_maskrcnn.py
#
# Pinned to torchvision 0.21.0 — use the matching tag:
#   https://github.com/pytorch/vision/tree/v0.21.0/references/detection
#
raise ImportError(
    "detection.engine is a placeholder. "
    "See the comment at the top of this file for instructions."
)
