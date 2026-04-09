#!/usr/bin/env python3

"""
@name: run.py
@description: Runs embryo detection on bright-field microscopy image data using
a Mask R-CNN-based detector (EmbryoDetector). Detects embryo bounding boxes and
segmentation masks from the first time-point of an NDTiff image series, saves the
ROI boxes and masks as .npy files, and writes a color-overlay validation image.

Modes
-----
run  : Detect embryos, save ROI/mask arrays and a validation image to disk.
view : Detect embryos and display the annotated image in an interactive window.

Usage
-----
    python run_embryo_detection.py -m run  -d <data_dir> [-c <config.ini>] [-t <image_type>]
    python run_embryo_detection.py -m view -d <data_dir> [-c <config.ini>] [-t <image_type>]

Environment
-----------
EMOTILITY_CFG : Path to the default .ini config file (overridden by -c).

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import argparse
from inspect import getmembers,isfunction
from typing import Optional
import logging
import numpy as np
import cv2

from embryo_detection.detector import EmbryoDetector
from embryo_detection import aux

def _trim_detections(
        boxes: np.ndarray,
        masks: np.ndarray,
        roi_x: int,
        roi_y: int) -> tuple[np.ndarray, np.ndarray]:
    """Trim each detection to a fixed (roi_x, roi_y) window centered on the box center.

    Parameters
    ----------
    boxes : np.ndarray, shape (N, 4)
        Bounding boxes in ``[x1, y1, x2, y2]`` pixel coordinates.
    masks : np.ndarray, shape (N, H, W)
        Binary segmentation masks (1 inside embryo, 0 outside).
    roi_x : int
        Width of the trimmed ROI.
    roi_y : int
        Height of the trimmed ROI.

    Returns
    -------
    trimmed_boxes : np.ndarray, shape (N, 4)
        Boxes centered on the detection center with dimensions (roi_x, roi_y).
        If the window would extend past the image boundary it is shifted to
        maintain the full (roi_x, roi_y) dimensions.
    trimmed_masks : np.ndarray, shape (N, roi_y, roi_x)
        Masks cropped to the ROI region for each detection.
    """
    trimmed_boxes = []
    trimmed_masks = []
    h, w = masks.shape[1], masks.shape[2]
    for box, mask in zip(boxes, masks):
        cx = int(round((box[0] + box[2]) / 2))
        cy = int(round((box[1] + box[3]) / 2))
        x1 = cx - roi_x // 2
        x2 = x1 + roi_x
        y1 = cy - roi_y // 2
        y2 = y1 + roi_y
        if x1 < 0:
            x1 = 0
            x2 = roi_x
        elif x2 > w:
            x2 = w
            x1 = w - roi_x
        if y1 < 0:
            y1 = 0
            y2 = roi_y
        elif y2 > h:
            y2 = h
            y1 = h - roi_y
        trimmed_boxes.append([x1, y1, x2, y2])
        trimmed_masks.append(mask[y1:y2, x1:x2].copy())
    return np.array(trimmed_boxes, dtype=boxes.dtype), np.array(trimmed_masks, dtype=masks.dtype)


def _build_detection_image(
        img: np.ndarray,
        boxes: np.ndarray,
        masks: np.ndarray,
        scores: np.ndarray) -> np.ndarray:
    """Render detection results as a color-annotated BGR image.

    Converts *img* to an 8-bit BGR array, paints each segmentation mask with a
    semi-transparent color overlay, and draws a bounding box with a
    ``<index>: <score>`` label for every detected embryo.

    Parameters
    ----------
    img : np.ndarray
        Source image (grayscale 2-D, or channel-first 3-D with shape
        ``(1|3, H, W)``).  16-bit inputs are rescaled to [0, 255].
    boxes : np.ndarray, shape (N, 4)
        Bounding boxes in ``[x1, y1, x2, y2]`` pixel coordinates.
    masks : np.ndarray, shape (N, roi_y, roi_x)
        Binary segmentation masks cropped to each ROI (1 inside embryo, 0 outside).
    scores : np.ndarray, length N
        Detection confidence scores in [0, 1].

    Returns
    -------
    display : np.ndarray, shape (H, W, 3), dtype uint8
        Annotated BGR image suitable for ``cv2.imwrite`` / ``cv2.imshow``.
    """
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = (arr / arr.max() * 255).astype(np.uint8) if arr.max() > 0 else arr.astype(np.uint8)
    if arr.ndim == 2:
        display = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = arr.transpose(1, 2, 0)
        display = cv2.cvtColor(arr if arr.shape[2] == 3 else arr[:,:,0],
                               cv2.COLOR_RGB2BGR if arr.shape[2] == 3 else cv2.COLOR_GRAY2BGR)
    else:
        display = arr.copy()

    colors = [(0,255,0),(0,0,255),(255,0,0),(0,255,255),(255,0,255),(255,255,0)]
    overlay = display.copy()
    for i, (mask, box) in enumerate(zip(masks, boxes)):
        x1, y1, x2, y2 = box.astype(int)
        color = colors[i % len(colors)]
        roi_view = overlay[y1:y2, x1:x2]
        roi_view[mask[:roi_view.shape[0], :roi_view.shape[1]] == 1] = color
    display = cv2.addWeighted(display, 0.6, overlay, 0.4, 0)

    for i, (box, score) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = box.astype(int)
        color = colors[i % len(colors)]
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        cv2.putText(display, f'{i}: {score:.2f}', (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    return display


def detection(
        image: str,
        model_path: str,
        roi_x: int,
        roi_y: int,
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Detect embryos and save results to disk.

    Runs inference on a pre-loaded image array and writes three output files:

    * ``<data_dir>/processing/rois.npy`` — bounding boxes.
    * ``<data_dir>/processing/masks.npy`` — segmentation masks.
    * ``<data_dir>/validation/embryo_detection.png`` — annotated BGR image.

    Parameters
    ----------
    image : str
        Path to a ``.npy`` file containing the image array (caller handles loading).
    model_path : str
        Path to the trained EmbryoDetector model weights.
    roi_x : int
        Width of the trimmed ROI window in pixels.
    roi_y : int
        Height of the trimmed ROI window in pixels.
    data_dir : str
        Root data directory.
    **kwargs
        Ignored; absorbs extra arguments from ``argparse.Namespace``.
    """
    if logger is None: logger=aux.setup_logging(data_dir,'embryo-detection')

    logger.info(f'Loading model: {model_path}')

    detector = EmbryoDetector(model_path)

    img = np.load(image)
    boxes,masks,scores = detector(img)
    boxes,masks = _trim_detections(boxes, masks, roi_x, roi_y)

    logger.info(f'Detected {len(scores)} embryos')
    
    #Save rois
    np.save(aux.path_rois(data_dir),boxes)
    logger.info(f"Saved roi detections to: {aux.path_rois(data_dir)}")

    #Save masks
    np.save(aux.path_masks(data_dir),masks)
    logger.info(f"Saved embryo segmentations to: {aux.path_masks(data_dir)}")

    validation_path = aux.path_validation_detection(data_dir)

    # Make and save image
    display = _build_detection_image(img, boxes, masks, scores)
    cv2.imwrite(validation_path, display)
    logger.info(f"Saved validation to: {validation_path}")


def validate(
        image: str,
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Load saved detection results and write a validation image to disk.

    Reads ``rois.npy`` and ``masks.npy`` from *data_dir*, loads the image
    array, and saves an annotated BGR validation image.

    Parameters
    ----------
    image : str
        Path to a ``.npy`` file containing the image array.
    data_dir : str
        Root data directory.
    **kwargs
        Ignored; absorbs extra arguments from ``argparse.Namespace``.
    """
    if logger is None:
        logger = aux.setup_logging(data_dir, 'embryo-detection')

    boxes = np.load(aux.path_rois(data_dir))
    masks = np.load(aux.path_masks(data_dir))
    scores = np.ones(len(boxes))
    logger.info(f'Loaded {len(boxes)} detections from {aux.path_rois(data_dir)}')

    display = _build_detection_image(np.load(image), boxes, masks, scores)
    validation_path = aux.path_validation_detection(data_dir)
    cv2.imwrite(validation_path, display)
    logger.info(f'Saved validation to: {validation_path}')

if __name__=="__main__":
    MODES = {name: obj for name, obj in getmembers(sys.modules[__name__], isfunction) if not name.startswith('_')}

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('-m','--mode',
                        action = 'store',
                        choices = list(MODES.keys()),
                        required = True,
                        help = 'Function call')

    parser.add_argument('--image',
                dest = 'image',
                action = 'store',
                default = None,
                required = True,
                help = 'Path to .npy image array (caller handles loading)')

    parser.add_argument('--model_path',
                dest = 'model_path',
                action = 'store',
                default = None,
                required = False,
                help = 'Path to model weights (required for detection)')

    parser.add_argument('--roi_x',
                dest = 'roi_x',
                action = 'store',
                type = int,
                default = None,
                required = False,
                help = 'ROI width in pixels (required for detection)')

    parser.add_argument('--roi_y',
                dest = 'roi_y',
                action = 'store',
                type = int,
                default = None,
                required = False,
                help = 'ROI height in pixels (required for detection)')

    parser.add_argument('-d','--dir',
                dest = 'data_dir',
                action = 'store',
                default = None,
                required = True,
                help = 'Data directory')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
