"""Colour recovery v2 - DDColor (transformer-based, higher quality than v1).

colorize_gray_v2(gray_uint8) -> colour_uint8

DDColor (Kang et al., 2023) via ModelScope, model 'iic/cv_ddcolor_image-colorization'.
Weights auto-download to the ModelScope cache on first use (~few hundred MB).
Compared with v1 (Zhang siggraph17) it gives more vivid, natural colours; it is a
heavier dependency (modelscope + opencv) and a little slower.

Note: the ModelScope DDColor pipeline consumes and returns BGR images, so the
output is converted back to RGB here.
"""
import numpy as np

_PIPE = None


def get_colorizer_v2():
    """Load (once) the DDColor pipeline."""
    global _PIPE
    if _PIPE is None:
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks
        _PIPE = pipeline(Tasks.image_colorization,
                         model='iic/cv_ddcolor_image-colorization')
    return _PIPE


def colorize_gray_v2(gray):
    """gray: (H,W) or (H,W,1)/(H,W,3) grayscale uint8 -> (H,W,3) uint8 colour (RGB)."""
    gray = np.asarray(gray)
    if gray.ndim == 3:
        gray = gray[..., 0]
    rgb3 = np.stack([gray] * 3, axis=-1)                 # 3-channel gray (order-agnostic)
    out_bgr = get_colorizer_v2()(rgb3)['output_img']     # DDColor returns BGR
    out_rgb = np.ascontiguousarray(out_bgr[..., ::-1])   # BGR -> RGB
    if out_rgb.shape[:2] != gray.shape[:2]:              # safety: match input size
        from PIL import Image
        out_rgb = np.array(Image.fromarray(out_rgb).resize(
            (gray.shape[1], gray.shape[0])))
    return out_rgb
