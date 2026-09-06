"""One place that turns a frame on disk into an image payload for an LLM.

Frames are extracted at whatever resolution the source video had, which in
this corpus means 1920x1080 and in several videos 3840x2160, saved as PNG.
That is the right thing to keep on disk, because the participant sees those
frames in the browser and the thesis reproduces them. It is the wrong thing
to put on the wire.

Measured on eight School Math frames against gpt-5.4, the same vision
re-ranking call:

    full PNG      14.46 MB uploaded   8.47 s   19,644 input tokens
    1024px JPEG    0.76 MB uploaded   1.41 s    5,588 input tokens

Nineteen times less upload, six times faster, three and a half times fewer
input tokens, and the frames came back in the same order. Nothing was lost
because nothing was gained in the first place: a vision model resizes what
it receives into fixed tiles before it looks at anything, so every pixel
above that threshold is paid for twice, once in upload time and once in
tokens, and then discarded.

1024 on the long side is chosen to sit above what the tiler wants, so the
downscale is never the binding constraint on what the model can read. OCR
of small on-screen text is the demanding case here and it survives at this
size; going to 768 starts to cost lecture slides.
"""

import base64
import io
import os
from functools import lru_cache

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:  # pragma: no cover - PIL ships with the app
    PIL_AVAILABLE = False


# Long side, in pixels, of an image sent to a vision model.
VISION_MAX_SIDE = 1024

# JPEG quality. 82 is visually indistinguishable from the PNG at this size
# and roughly a third of the bytes of 95.
VISION_JPEG_QUALITY = 82


@lru_cache(maxsize=1024)
def _encode(path: str, mtime: float, size: int) -> str:
    """Cached by path and by the file's own mtime and size.

    Keying on the file's stamps rather than the path alone means a
    re-extracted frame is re-encoded rather than served from a stale entry,
    and re-sending the same frame costs nothing. That happens on every
    question, because the frames the vision judge ranks are largely the same
    frames the generator is then asked to answer from.
    """
    if PIL_AVAILABLE:
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((VISION_MAX_SIDE, VISION_MAX_SIDE), Image.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=VISION_JPEG_QUALITY, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
        except Exception:
            pass

    # Whatever went wrong, sending the original is better than sending
    # nothing, so the slow path stays available rather than raising.
    try:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return ""


def image_data_url(path: str) -> str:
    """A data URL for one frame, downscaled and JPEG encoded.

    Returns "" when the file cannot be read, which every caller already
    treats as "skip this frame".
    """
    if not path or not os.path.exists(path):
        return ""
    try:
        stat = os.stat(path)
    except OSError:
        return ""
    return _encode(path, stat.st_mtime, stat.st_size)
