"""check_gpu.py - Is this machine actually using its GPU?

Every heavy stage of the pipeline can run on a GPU, and every one of them
falls back to the CPU silently when it cannot. Silent fallback is the
problem: the run still finishes, just many times slower, and nothing says
why. This checks each stage and says which device it picked.

Run:
    python check_gpu.py               report what each stage will use
    python check_gpu.py --benchmark   also time OCR on a real frame

The benchmark is the honest answer to "is it worth it". It runs the same
OCR twice, once pinned to the CPU and once on the GPU, over a frame from
the demo corpus, and reports the ratio.
"""

import argparse
import os
import sys
import time


def setup_console():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def rule(title):
    print(f"\n{title}")
    print("─" * max(56, len(title)))


def check_torch():
    rule("PyTorch")
    try:
        import torch
    except ImportError:
        print("  torch is not installed.")
        return False

    build = torch.__version__
    cuda_ok = torch.cuda.is_available()
    print(f"  version            {build}")
    print(f"  built with CUDA    {torch.version.cuda or 'no (CPU-only build)'}")
    print(f"  CUDA available     {cuda_ok}")

    if cuda_ok:
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            cap = torch.cuda.get_device_capability(i)
            print(f"  device {i}           {name}")
            print(f"  memory             {total:.1f} GiB")
            print(f"  compute capability {cap[0]}.{cap[1]}")
    elif "+cpu" in build or torch.version.cuda is None:
        print("\n  This is the CPU-only build of torch. A GPU cannot be used")
        print("  until the CUDA build replaces it. See the README.")
    else:
        print("\n  torch has CUDA support but no usable device was found.")
        print("  Check the driver with: nvidia-smi")
    return cuda_ok


def check_ocr():
    rule("OCR (EasyOCR)")
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from processors.ocr_processor import OCRProcessor
    except Exception as e:
        print(f"  could not import the OCR processor: {e}")
        return
    on_gpu = OCRProcessor._gpu_available()
    print(f"  will run on        {'GPU' if on_gpu else 'CPU'}")
    if not on_gpu:
        print("  OCR dominates corpus preparation, so this is the one that")
        print("  matters most for how long a re-extraction takes.")


def check_whisper():
    rule("Transcription (Whisper)")
    try:
        import whisper  # noqa: F401
    except ImportError:
        print("  whisper is not installed; the pipeline falls back to")
        print("  SpeechRecognition, which has no timestamps.")
        return
    try:
        import torch
        device = "GPU" if torch.cuda.is_available() else "CPU"
    except Exception:
        device = "CPU"
    print(f"  will run on        {device}")


def check_embeddings():
    rule("Local embeddings (JinaCLIP-v2)")
    use_local = os.getenv("USE_LOCAL_EMBEDDINGS", "false").lower() in ("true", "1", "yes")
    if not use_local:
        print("  not in use: embeddings come from the Gemini API, which runs")
        print("  on their hardware and is unaffected by the local GPU.")
        print("  Set USE_LOCAL_EMBEDDINGS=true to switch to the local model.")
        return
    try:
        import torch
        device = "GPU" if torch.cuda.is_available() else "CPU"
    except Exception:
        device = "CPU"
    print(f"  will run on        {device}")


def find_sample_frame():
    """Any extracted frame from the demo corpus, for the benchmark."""
    for root, _dirs, files in os.walk("demo_data"):
        for name in sorted(files):
            if name.lower().endswith((".png", ".jpg")):
                return os.path.join(root, name)
    return None


def benchmark():
    rule("OCR benchmark")
    frame = find_sample_frame()
    if not frame:
        print("  no extracted frames found under demo_data/ to test with.")
        return
    print(f"  frame: {frame}")

    try:
        import torch
        import easyocr
    except ImportError as e:
        print(f"  cannot benchmark: {e}")
        return
    if not torch.cuda.is_available():
        print("  no GPU available, so there is nothing to compare against.")
        return

    results = {}
    for label, use_gpu in (("CPU", False), ("GPU", True)):
        try:
            reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
            reader.readtext(frame)          # warm up, excluded from timing
            start = time.perf_counter()
            for _ in range(3):
                reader.readtext(frame)
            results[label] = (time.perf_counter() - start) / 3
            print(f"  {label}: {results[label]:.2f}s per frame")
        except Exception as e:
            print(f"  {label}: failed ({e})")
        finally:
            reader = None
            if use_gpu:
                torch.cuda.empty_cache()

    if len(results) == 2 and results["GPU"] > 0:
        speedup = results["CPU"] / results["GPU"]
        print(f"\n  GPU is {speedup:.1f}x faster on this frame.")
        print(f"  A corpus run measured at 21 hours on the CPU would be")
        print(f"  roughly {21 / speedup:.1f} hours, assuming OCR dominates.")


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", action="store_true",
                    help="time OCR on the CPU against the GPU")
    args = ap.parse_args()

    print("\nGPU readiness check")
    has_gpu = check_torch()
    check_ocr()
    check_whisper()
    check_embeddings()
    if args.benchmark:
        benchmark()

    rule("Summary")
    if has_gpu:
        print("  The GPU is available and the pipeline will use it.")
    else:
        print("  Everything will run on the CPU.")
    print()


if __name__ == "__main__":
    main()
