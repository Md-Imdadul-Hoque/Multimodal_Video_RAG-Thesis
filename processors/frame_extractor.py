"""
processors/frame_extractor.py - Scene detection and key frame extraction.

Uses OpenCV histogram comparison and pixel-difference analysis
to detect meaningful scene changes, plus DCT perceptual hashing
(pHash) to recognise frames whose content was already saved.
"""

import cv2
import numpy as np

# Characters stripped from the edges of an OCR token. Kept as a raw string
# constant so the backslash needs no escaping and cannot silently become an
# invalid escape sequence inside the expression that uses it.
PUNCTUATION = r""".,!?:;"'()[]{}|/\-_"""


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

    # ── On-screen text comparison ─────────────────────────────
    # OCR on consecutive frames of the same scene is not stable. Measured
    # on real cooking footage, the same channel watermark was read as
    # "preppy kitche" on one frame and "preppy kitcher" on the next. A set
    # based word overlap counts those as two different words and reports
    # 0.33, which is low enough to look like a genuine content change. That
    # single character of noise was both creating duplicate candidates and
    # then blocking them from being merged.
    #
    # Comparing tokens with a character level ratio absorbs that noise,
    # while still separating genuinely different text: "preppy kitche"
    # against "preppy kitcher" scores 1.00, and "step one" against
    # "step two" scores 0.33, which is what we want in each case.

    TOKEN_MATCH_RATIO = 0.82   # two tokens are "the same word" above this

    @staticmethod
    def ocr_tokens(text: str) -> list:
        """Normalised word tokens from an OCR string.

        Lowercased, stripped of punctuation, and with tokens of two
        characters or fewer dropped, since those are mostly OCR artefacts
        and carry little discriminating power.
        """
        out = []
        for word in (text or "").split():
            token = word.strip(PUNCTUATION).lower()
            if len(token) > 2:
                out.append(token)
        return out

    @staticmethod
    def token_similarity(token_a: str, token_b: str) -> float:
        """Character level similarity of two words, 0.0 to 1.0."""
        from difflib import SequenceMatcher
        if token_a == token_b:
            return 1.0
        return SequenceMatcher(None, token_a, token_b).ratio()

    @classmethod
    def text_similarity(cls, text_a: str, text_b: str) -> float:
        """Fuzzy word overlap between two OCR strings, 0.0 to 1.0.

        A Jaccard ratio over the SET of words on each frame, in which two
        words count as the same when they are character similar rather than
        byte identical.

        Comparing the words as a set, rather than as the raw token list, is
        load bearing. A whiteboard reads "how many do you have how many
        more", and counting "how" and "many" twice on each side inflates the
        union and drags the score down: text that is word for word identical
        scored 0.60 instead of 1.00, fell under the change threshold, and
        triggered a save. Measured on a maths lesson, that alone took the
        OCR-change trigger from 95 fires to 179 and left the video with more
        frames after the redundancy work than before it.
        """
        tokens_a = list(dict.fromkeys(cls.ocr_tokens(text_a)))
        tokens_b = list(dict.fromkeys(cls.ocr_tokens(text_b)))
        if not tokens_a or not tokens_b:
            return 0.0

        # Words that match exactly are paired first, and only what is left
        # over is matched approximately. Doing it the other way round lets a
        # greedy approximate match consume a word that an exact match needed.
        #
        # Measured over the 3359 consecutive OCR pairs in the corpus, this
        # scores higher than the plain word overlap it replaces on 1209
        # pairs and identically on 2141. Nine still score marginally lower,
        # by at most 0.02, because this tokeniser also strips |/\-_ from the
        # edges of a word and so does not always produce the same tokens to
        # intersect. That is not a guarantee of never scoring lower, and it
        # should not be described as one. What was checked instead is the
        # thing that actually changes behaviour: no pair anywhere in the
        # corpus crosses from at or above the change threshold to below it,
        # so this cannot cause a save that the old rule would not have made.
        exact = set(tokens_a) & set(tokens_b)
        matched = len(exact)

        rest_a = [t for t in tokens_a if t not in exact]
        unmatched = [t for t in tokens_b if t not in exact]
        for token in rest_a:
            best, best_ratio = None, 0.0
            for candidate in unmatched:
                ratio = cls.token_similarity(token, candidate)
                if ratio > best_ratio:
                    best, best_ratio = candidate, ratio
            if best is not None and best_ratio >= cls.TOKEN_MATCH_RATIO:
                unmatched.remove(best)
                matched += 1

        union = len(tokens_a) + len(tokens_b) - matched
        return matched / union if union else 0.0
