"""Demo/test: frame extraction WITH vs WITHOUT perceptual-hash deduplication.

Builds a synthetic 10s video (slide A 0-4s, slide B 4-7s, slide A again
7-10s, plus compression-like noise) and runs the extractor both ways.

Expected: old behaviour saves ~7 frames (5 of them copies of slide A);
deduplicated behaviour saves exactly 2 unique frames and records the
on-screen time spans of each, including slide A's reappearance.

Run:  python test_dedup.py
"""
import sys, os, tempfile
sys.path.insert(0, '.')
import warnings; warnings.filterwarnings('ignore')
import numpy as np, cv2
from processors.video_processor import VideoProcessor


def make_slide(seed):
    r = np.random.default_rng(seed)
    img = np.full((360, 640, 3), 235, np.uint8)
    for _ in range(6):
        x, y = int(r.integers(20, 400)), int(r.integers(20, 300))
        w, h = int(r.integers(80, 200)), int(r.integers(10, 30))
        img[y:y+h, x:x+w] = r.integers(0, 120)
    return img


def make_proc():
    proc = VideoProcessor.__new__(VideoProcessor)
    proc.temp_dir = None
    proc.custom_output_folder = None
    proc.extracted_frames_count = 0
    proc.frame_metadata = []
    proc.video_metadata = {}
    proc.use_ocr = False
    proc.ocr_processor = None
    return proc


# 10s video @ 10fps: slide A (0-4s), slide B (4-7s), slide A AGAIN (7-10s),
# with per-frame compression-like noise so frames are not bit-identical.
A, B = make_slide(1), make_slide(2)
outdir = tempfile.mkdtemp()
vp = os.path.join(outdir, 'test.mp4')
w = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 360))
for i in range(100):
    base = A if (i < 40 or i >= 70) else B
    noise = np.random.default_rng(i).integers(-3, 4, base.shape, np.int16)
    w.write(np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8))
w.release()

print('=== WITH dedup (threshold 4) ===')
proc = make_proc()
ok, n = proc.extract_frames_with_ocr(vp, outdir, max_interval_sec=1.5)
print('saved:', n, '| merged:', proc.duplicates_merged)
for m in proc.frame_metadata:
    spans = [[round(s, 1), round(e, 1)] for s, e in m['spans']]
    print('  frame {} @ {:.1f}s reason={} spans={}'.format(
        m['frame_number'], m['timestamp_sec'], m['save_reason'], spans))
pngs = [f for f in os.listdir(outdir) if f.endswith('.png')]
print('PNG files on disk:', len(pngs))

print()
print('=== WITHOUT dedup (threshold -1, old behaviour) ===')
proc2 = make_proc()
ok2, n2 = proc2.extract_frames_with_ocr(
    vp, tempfile.mkdtemp(), max_interval_sec=1.5, dedup_hash_threshold=-1)
print('saved:', n2, '| merged:', proc2.duplicates_merged)
for m in proc2.frame_metadata:
    print('  frame {} @ {:.1f}s reason={}'.format(
        m['frame_number'], m['timestamp_sec'], m['save_reason']))
