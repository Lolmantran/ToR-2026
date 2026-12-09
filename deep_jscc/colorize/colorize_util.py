"""Thin wrapper around Zhang et al. 'Colorful Image Colorization' (eccv16).

colorize_gray(gray_uint8) -> colour_uint8

Used as the final receiver step of the pipeline: the grayscale reconstruction
is turned into a plausible colour image. Note: the colours are predicted, not
recovered, so the result looks natural but does not match the true original
colours pixel for pixel.
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colorizers import eccv16, siggraph17, preprocess_img, postprocess_tens

_MODEL = None


def get_colorizer():
    """Load (once) the pretrained colorizer. Uses siggraph17, which gives more
    natural, less desaturated colours than eccv16 (swap the call below to compare).
    Weights auto-download to the torch hub cache on first call (~130 MB)."""
    global _MODEL
    if _MODEL is None:
        _MODEL = siggraph17(pretrained=True).eval()
    return _MODEL


def colorize_gray(gray):
    """gray: (H,W) or (H,W,1) or (H,W,3) grayscale uint8 -> (H,W,3) uint8 colour."""
    gray = np.asarray(gray)
    if gray.ndim == 3:
        gray = gray[..., 0]
    rgb = np.stack([gray] * 3, axis=-1)                 # L-only RGB
    tl_orig, tl_rs = preprocess_img(rgb, HW=(256, 256))
    with torch.no_grad():
        out = postprocess_tens(tl_orig, get_colorizer()(tl_rs))
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)
