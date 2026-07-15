"""
processors/frame_extractor.py - Scene detection and key frame extraction.

Uses OpenCV histogram comparison and pixel-difference analysis
to detect meaningful scene changes, plus DCT perceptual hashing
(pHash) to recognise frames whose content was already saved.
"""

import cv2
import numpy as np


class ImprovedFrameExtractor:
    """Static helpers for comparing consecutive video frames."""

    @staticmethod
    def calculate_histogram(frame, bins: int = 64):
        """Calculate colour histogram for an HSV frame."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv], [0, 1, 2], None,
            [bins, bins, bins], [0, 180, 0, 256, 0, 256],
        )
        hist = cv2.normalize(hist, hist).flatten()
        return hist

    @staticmethod
    def histogram_difference(hist1, hist2, method=cv2.HISTCMP_CORREL) -> float:
        """Compare two histograms (correlation: 1.0 = identical)."""
        return cv2.compareHist(hist1, hist2, method)

    @staticmethod
    def calculate_frame_difference(frame1, frame2) -> float:
        """Mean absolute pixel-level difference between two frames."""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        return float(np.mean(cv2.absdiff(gray1, gray2)))

    # ── Perceptual hashing (duplicate detection) ─────────────
    @staticmethod
    def compute_phash(frame, hash_size: int = 8, highfreq_factor: int = 4) -> np.ndarray:
        """64-bit DCT perceptual hash (pHash) of a BGR frame.

        The frame is downscaled to 32×32 grayscale, transformed with a
        DCT, and the low-frequency 8×8 corner is thresholded at its
        median. Two frames with the same visual content produce hashes
        with a Hamming distance near 0, regardless of compression noise
        or minor pixel jitter — unlike raw pixel comparison.
        """
        size = hash_size * highfreq_factor
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
        dct = cv2.dct(np.float32(resized))
        dct_low = dct[:hash_size, :hash_size]
        return (dct_low > np.median(dct_low)).flatten()

    @staticmethod
    def hamming_distance(hash1: np.ndarray, hash2: np.ndarray) -> int:
        """Number of differing bits between two perceptual hashes."""
        return int(np.count_nonzero(hash1 != hash2))

    @staticmethod
    def nearest_hash(candidate_hash: np.ndarray, saved_hashes: list):
        """(index, Hamming distance) of the closest stored hash.

        Compares the candidate against ALL previously saved hashes
        (vectorised XOR), so recurring content (slide A → B → back to A)
        is caught, not just consecutive repeats.
        Returns (-1, 64) when there are no stored hashes.
        """
        if not saved_hashes:
            return -1, 64
        distances = np.count_nonzero(
            np.asarray(saved_hashes) != candidate_hash, axis=1,
        )
        nearest = int(np.argmin(distances))
        return nearest, int(distances[nearest])

    @staticmethod
    def find_duplicate(candidate_hash: np.ndarray, saved_hashes: list,
                       max_distance: int) -> int:
        """Index of the closest stored hash within max_distance, else -1."""
        if not saved_hashes or max_distance < 0:
            return -1
        nearest, dist = ImprovedFrameExtractor.nearest_hash(
            candidate_hash, saved_hashes,
        )
        return nearest if dist <= max_distance else -1

    # ── Compact colour histogram (duplicate confirmation) ────
    @staticmethod
    def compact_histogram(frame, bins: int = 8):
        """Small HSV histogram (bins³ values) for cheap per-frame storage.

        Colour distribution is position-invariant: a hand moving across
        the frame changes the pHash (spatial structure) but barely moves
        the histogram. So when the pHash distance falls in the ambiguous
        zone, a high histogram correlation confirms "same scene, minor
        motion" while a genuinely new scene stays below it.
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv], [0, 1, 2], None,
            [bins, bins, bins], [0, 180, 0, 256, 0, 256],
        )
        return cv2.normalize(hist, hist).flatten()

    # ── Hash (de)serialisation for frame_metadata persistence ─
    @staticmethod
    def phash_to_hex(phash: np.ndarray) -> str:
        """Serialise a 64-bit boolean pHash to a 16-char hex string."""
        bits = np.asarray(phash, dtype=np.uint8)
        return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"

    @staticmethod
    def hex_to_phash(hex_str: str, n_bits: int = 64) -> np.ndarray:
        """Inverse of phash_to_hex."""
        value = int(hex_str, 16)
        return np.array(
            [(value >> (n_bits - 1 - i)) & 1 for i in range(n_bits)],
            dtype=bool,
        )
