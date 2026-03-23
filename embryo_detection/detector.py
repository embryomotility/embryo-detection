"""
Inference-only embryo detector.
"""

import numpy as np
import torch
from torchvision.transforms.v2 import functional as F

from .model import build_model


class EmbryoDetector:
    def __init__(self, weights_path, num_classes=2, threshold=0.5, device=None):
        if device is None:
            device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.device = device
        self.threshold = threshold

        self.model = build_model(num_classes)
        self.model.load_state_dict(torch.load(weights_path, map_location=device))
        self.model.to(device)
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, image):
        """
        Run inference on a single image.

        Args:
            image: numpy array (H, W) or (C, H, W) or (H, W, C), uint8 or float32

        Returns:
            boxes  (N, 4) float32 numpy array in XYXY format
            masks  (N, H, W) uint8 numpy array
            scores (N,) float32 numpy array
        """
        tensor = self._to_tensor(image).to(self.device)
        outputs = self.model([tensor])[0]

        keep = outputs['scores'] >= self.threshold
        boxes  = outputs['boxes'][keep].cpu().numpy()
        masks  = (outputs['masks'][keep, 0] >= 0.5).cpu().numpy().astype(np.uint8)
        scores = outputs['scores'][keep].cpu().numpy()

        return boxes, masks, scores

    def _to_tensor(self, image):
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = arr[np.newaxis]          # (1, H, W)
        elif arr.ndim == 3 and arr.shape[2] in (1, 3):
            arr = arr.transpose(2, 0, 1)   # (H, W, C) -> (C, H, W)
        tensor = torch.as_tensor(arr, dtype=torch.float32)
        if tensor.max() > 1.0:
            tensor = tensor / 255.0
        return tensor
