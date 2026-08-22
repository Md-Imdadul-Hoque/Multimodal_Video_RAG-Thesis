"""
processors/video_processor.py - Core video processing pipeline.

Handles:
  - Video file I/O and temp directory management
  - Key frame extraction with OCR
  - Audio extraction and speech-to-text
  - Text document generation per frame
"""

import json
import os
import shutil
import tempfile
import time
from collections import Counter
from datetime import timedelta
from typing import List, Tuple

import cv2
import streamlit as st
import speech_recognition as sr

from config import OCR_ENGINE
from processors.ocr_processor import OCRProcessor
from processors.frame_extractor import ImprovedFrameExtractor

# ── Two-tier duplicate detection (Phase 3b) ─────────────────────
# Tier 1: pHash Hamming distance <= dedup_hash_threshold → duplicate.
# Tier 2 ("gray zone"): foreground motion (a hand moving over a static
# scene) flips 18-30 of 64 pHash bits — far past any safe tier-1
# threshold, and in the SAME range as a change to a different slide with
# the same colour palette. Measurements on synthetic scenes:
#
#                          hamming   hist_correl   OCR text
#   same scene + motion     18-30      ~0.999       same
#   different slide         20-32      ~0.998       different
#   different scene         ~34        ~0.0            -
#
# Note what that table does and does not show. Colour separates a new
# scene from everything else, but it does NOT separate motion from a slide
# change, since both sit around 0.998. The on-screen text is the only
# signal that does, which is why the gray zone is DISABLED when OCR is off
# and tier 1 alone then behaves exactly like the original Phase 3.
GRAY_ZONE_BITS = 24
GRAY_ZONE_HIST_CORREL = 0.98

# The colour gate above was calibrated on synthetic slide-like scenes,
# where the moving object was small and dark. It does not survive contact
# with real footage. Measured on cooking video, two frames 0.67 s apart
# showing the same worktop, with identical on-screen text, correlated at
# 0.9042 because a hand and a slab of raw pink beef entered the frame. The
# 0.98 gate rejected a merge the text had already confirmed.
#
# Raising the threshold everywhere is not the answer either, because the
# same measurement shows colour cannot discriminate at all on slides: a
# different slide with the same palette also correlates around 0.998. So
# colour is a weak signal and text is the strong one, and the gate is
# restructured to say so.
#
#   both frames carry content text and it agrees  ->  merge, provided
#       colour does not actively contradict it (>= GRAY_ZONE_HIST_FLOOR)
#   neither frame carries content text            ->  colour is all there
#       is, so demand the strict correlation (>= GRAY_ZONE_HIST_CORREL)
#   anything else                                 ->  keep both frames
GRAY_ZONE_HIST_FLOOR = 0.80

# Text that appears on almost every frame of a video is branding, not
# content. A channel watermark drove both faults found in the cooking
# video: its OCR noise created duplicate candidates through the ocr_change
# trigger, and then blocked those same candidates from being merged. It is
# tracked as it goes rather than in a second pass, because extraction is a
# single streaming walk over the video.
PERSISTENT_TOKEN_RATIO = 0.6   # seen on this share of frames -> branding
PERSISTENT_MIN_FRAMES = 8      # too few frames to judge before this


class VideoProcessor:
    """Orchestrates the complete video → frames → text pipeline."""

    def __init__(self):
        self.temp_dir = None
        self.custom_output_folder = None
        self.extracted_frames_count = 0
        self.frame_metadata: list = []
        self.video_metadata: dict = {}
        self.use_ocr = True

        # Running counts of which OCR tokens keep reappearing, used to tell
        # branding apart from content. Reset per video in extract_frames.
        self._token_frames = Counter()
        self._canonical = {}
        self._text_frames_seen = 0
        self._persistent_cache = set()
        self._persistent_at = -1

        # OCR processor
        self.ocr_processor = OCRProcessor() if OCR_ENGINE else None

    # ── Directory management ─────────────────────────────────
    def set_output_folder(self, folder_path: str):
        self.custom_output_folder = folder_path
        os.makedirs(folder_path, exist_ok=True)

    def create_temp_directory(self) -> str:
        if self.custom_output_folder:
            self.temp_dir = self.custom_output_folder
            for f in os.listdir(self.temp_dir):
                fp = os.path.join(self.temp_dir, f)
                if os.path.isfile(fp):
                    os.remove(fp)
            return self.temp_dir
        if self.temp_dir:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        self.temp_dir = tempfile.mkdtemp()
        return self.temp_dir

    # ── Main processing entry point ──────────────────────────
    def process_uploaded_video(
        self,
        uploaded_file,
        progress_callback,
        hist_threshold: float = 0.7,
        diff_threshold: float = 15.0,
        min_interval: float = 0.3,
        max_interval: float = 2.0,
        extract_method: str = "hybrid",
        ocr_check_interval_sec: float = 1.0,
        ocr_text_change_threshold: float = 0.6,
        dedup_hash_threshold: int = 4,
    ) -> bool:
        """Process uploaded video: extract frames, OCR, audio, text docs."""
        try:
            output_folder = self.create_temp_directory()

            video_path = os.path.join(output_folder, "temp_video.mp4")
            with open(video_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            st.info(f"📁 Processing: {uploaded_file.name}")
            progress_callback.progress(0.1)

            # Extract frames
            success, frame_count = self.extract_frames_with_ocr(
                video_path, output_folder,
                hist_threshold=hist_threshold,
                diff_threshold=diff_threshold,
                min_interval_sec=min_interval,
                max_interval_sec=max_interval,
                extract_method=extract_method,
                ocr_check_interval_sec=ocr_check_interval_sec,
                ocr_text_change_threshold=ocr_text_change_threshold,
                dedup_hash_threshold=dedup_hash_threshold,
            )
            if not success:
                return False
            progress_callback.progress(0.5)

            # Generate text documents
            st.info("📄 Generating text documents for frames...")
            doc_files, combined_doc_path = self.generate_frame_text_documents(output_folder)
            progress_callback.progress(0.6)

            # Audio transcription
            st.info("🎤 Extracting audio transcription...")
            transcription = self.extract_audio_transcription(video_path)
            progress_callback.progress(0.7)

            # Store metadata
            self.video_metadata = {
                "filename": uploaded_file.name,
                "frame_count": frame_count,
                "duplicates_merged": getattr(self, "duplicates_merged", 0),
                "output_folder": output_folder,
                "transcription": transcription,
                "transcription_segments": getattr(self, "transcription_segments", []),
                "frames_with_text": sum(
                    1 for m in self.frame_metadata if m.get("has_text", False)
                ),
                "text_documents": doc_files,
                "combined_text_doc": combined_doc_path,
            }
            return True

        except Exception as e:
            st.error(f"❌ Processing error: {e}")
            import traceback
            st.error(traceback.format_exc())
            return False

    # ── On-screen text, and what counts as content ───────────
    def _reset_text_tracking(self):
        """Start counting persistent text again for a new video."""
        self._token_frames = Counter()   # canonical token -> frames seen on
        self._canonical = {}             # raw token -> canonical token
        self._text_frames_seen = 0
        self._persistent_cache = set()
        self._persistent_at = -1

    def _canonical_token(self, token: str) -> str:
        """Fold a token onto the first similar one already counted.

        Without this the counts are meaningless for exactly the text this
        is meant to catch. Measured on the cooking video, one watermark was
        read as "kitchen" 35 times, "kitcher" 24 times and "kitchcn" 6
        times, so counting them separately hides a word that is really on
        65 frames behind three that each look occasional.
        """
        existing = self._canonical.get(token)
        if existing is not None:
            return existing
        for known in self._token_frames:
            if (ImprovedFrameExtractor.token_similarity(token, known)
                    >= ImprovedFrameExtractor.TOKEN_MATCH_RATIO):
                self._canonical[token] = known
                return known
        self._canonical[token] = token
        return token

    def _note_text(self, text: str):
        """Record one frame's OCR towards the persistent-text counts.

        Counted once per frame rather than once per occurrence, so a word
        repeated across a slide does not look like branding.
        """
        self._text_frames_seen += 1
        seen = {
            self._canonical_token(t)
            for t in set(ImprovedFrameExtractor.ocr_tokens(text))
        }
        for token in seen:
            self._token_frames[token] += 1

    def _persistent_tokens(self) -> set:
        """Tokens seen often enough to be branding rather than content.

        Recomputed only when another frame's text has been counted, since
        this is consulted several times per frame during extraction and
        scanning the whole vocabulary each time is wasted work on a run
        that already takes hours.
        """
        if self._text_frames_seen < PERSISTENT_MIN_FRAMES:
            return set()
        if self._persistent_at == self._text_frames_seen:
            return self._persistent_cache
        floor = PERSISTENT_TOKEN_RATIO * self._text_frames_seen
        self._persistent_cache = {
            t for t, n in self._token_frames.items() if n >= floor
        }
        self._persistent_at = self._text_frames_seen
        return self._persistent_cache

    def _content_text(self, text: str) -> str:
        """The part of an OCR string that is not persistent branding.

        A watermark is on every frame, so it says nothing about whether
        two frames differ. Removing it before any comparison stops it from
        both creating duplicate candidates and vetoing their merge, which
        is what it was measured doing on the cooking video.
        """
        if not text:
            return ""
        persistent = self._persistent_tokens()
        if not persistent:
            return text
        kept = [
            token for token in ImprovedFrameExtractor.ocr_tokens(text)
            if self._canonical.get(token, token) not in persistent
        ]
        return " ".join(kept)

    def _ocr_text_word_overlap(self, text_a: str, text_b: str) -> float:
        """Similarity of the CONTENT text on two frames, 0.0 to 1.0.

        Branding is stripped from both sides first, then what remains is
        compared with a character level token match so that OCR reading the
        same word two ways does not register as a change.

        Two frames whose text was ENTIRELY branding score 1.0, not 0.0.
        They carry the same content, which is none, so nothing about the
        text distinguishes them. Reporting 0.0 there says the opposite and
        made the save trigger fire more often after branding removal than
        before it, which is how this was found: three videos got worse
        rather than better on the first measurement.

        One side having content and the other not is a real difference and
        still scores 0.0.
        """
        content_a = self._content_text(text_a)
        content_b = self._content_text(text_b)
        if not content_a and not content_b:
            return 1.0
        return ImprovedFrameExtractor.text_similarity(content_a, content_b)

    def extract_frames_with_ocr(
        self,
        video_path: str,
        output_folder: str,
        hist_threshold: float = 0.7,
        diff_threshold: float = 15.0,
        min_interval_sec: float = 0.5,
        max_interval_sec: float = 5.0,
        extract_method: str = "hybrid",
        ocr_check_interval_sec: float = 1.0,
        ocr_text_change_threshold: float = 0.6,
        dedup_hash_threshold: int = 4,
    ) -> Tuple[bool, int]:
        """Extract key frames via scene detection and run OCR on each.

        Phase 1 additions:
          - ocr_check_interval_sec: how often (in video time) to do a
            speculative OCR pass on frames that scene detection skipped
          - ocr_text_change_threshold: if word overlap with the last saved
            frame's OCR is BELOW this, save the frame even if no scene change

        This catches news-banner-style content where a small lower-third
        region changes (different headline) but the global frame metrics
        don't trigger a save.

        Phase 3 addition — perceptual-hash deduplication:
          - dedup_hash_threshold: before saving any candidate, its 64-bit
            pHash is compared against ALL previously saved frames. If the
            Hamming distance is <= this threshold, the frame is a duplicate
            and is NOT saved again. Instead, the matched frame's on-screen
            time "spans" are extended so the indexer can still attach the
            audio spoken while that content stayed on screen. Set to -1 to
            disable deduplication.

        This stops the max_interval heartbeat from writing dozens of
        identical copies of a static slide, and also catches content that
        REAPPEARS later in the video (slide A → B → back to A).
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                st.error("❌ Could not open video file")
                return False, 0

            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            min_interval_frames = int(min_interval_sec * fps)
            max_interval_frames = int(max_interval_sec * fps)
            ocr_check_interval_frames = max(1, int(ocr_check_interval_sec * fps))

            st.info(
                f"📊 **Video Info:** {width}×{height} | {fps:.1f} FPS | "
                f"{duration:.1f}s | OCR: {self.use_ocr and self.ocr_processor is not None}"
            )

            prev_frame, prev_hist = None, None
            frame_count, saved_count = 0, 0
            last_saved_frame = -min_interval_frames
            last_ocr_check_frame = -ocr_check_interval_frames
            # Cache the last saved frame's OCR so we can compare against it
            # in the OCR-aware trigger without rerunning OCR on it.
            last_saved_ocr_text = ""
            self.frame_metadata = []

            # Phase 3: pHash of every saved frame, aligned by index with
            # self.frame_metadata, so candidates can be checked against the
            # full history of saved content — not just the previous frame.
            # saved_hists holds each saved frame's compact colour histogram
            # for the gray-zone confirmation (Phase 3b).
            saved_hashes: list = []
            saved_hists: list = []
            duplicates_merged = 0
            # Two sightings of the same content closer than this are treated
            # as one continuous on-screen span; further apart, the content
            # re-appeared and gets a second span. While content stays on
            # screen the heartbeat guarantees a sighting at least every
            # max_interval, so 2× that covers jitter without absorbing the
            # time other content was visible in between.
            span_merge_gap_sec = 2.0 * max_interval_sec

            progress_bar = st.progress(0)
            status_text = st.empty()
            extractor = ImprovedFrameExtractor()
            # Branding is per video, so the counts start empty each time.
            self._reset_text_tracking()

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                progress_bar.progress(frame_count / total_frames)
                if frame_count % 100 == 0:
                    status_text.text(
                        f"Analyzing frame {frame_count}/{total_frames} "
                        f"| Unique scenes: {saved_count} "
                        f"| Duplicates merged: {duplicates_merged}"
                    )

                should_save, save_reason = False, ""
                current_time = frame_count / fps
                frames_since_last = frame_count - last_saved_frame

                if prev_frame is not None:
                    current_hist = extractor.calculate_histogram(frame)
                    hist_sim = extractor.histogram_difference(prev_hist, current_hist)
                    pixel_diff = extractor.calculate_frame_difference(prev_frame, frame)

                    if frames_since_last >= min_interval_frames:
                        if extract_method == "histogram" and hist_sim < hist_threshold:
                            should_save, save_reason = True, f"histogram_change ({hist_sim:.3f})"
                        elif extract_method == "difference" and pixel_diff > diff_threshold:
                            should_save, save_reason = True, f"pixel_diff ({pixel_diff:.2f})"
                        elif extract_method == "hybrid":
                            hc = hist_sim < hist_threshold
                            dc = pixel_diff > diff_threshold
                            if hc or dc:
                                should_save = True
                                parts = []
                                if hc: parts.append(f"hist:{hist_sim:.3f}")
                                if dc: parts.append(f"diff:{pixel_diff:.2f}")
                                save_reason = "+".join(parts)
                        elif extract_method == "interval" and frames_since_last >= max_interval_frames:
                            should_save, save_reason = True, "interval"

                    if frames_since_last >= max_interval_frames and not should_save:
                        should_save, save_reason = True, "max_interval"

                    # ─── OCR-aware trigger (Phase 1) ────────────────
                    # If scene detection didn't fire and we haven't hit
                    # max_interval, periodically check if the on-screen
                    # text has changed (rotating news banner case).
                    if (
                        not should_save
                        and self.use_ocr and self.ocr_processor is not None
                        and frames_since_last >= min_interval_frames
                        and (frame_count - last_ocr_check_frame) >= ocr_check_interval_frames
                        and last_saved_ocr_text  # only meaningful after first save
                    ):
                        last_ocr_check_frame = frame_count
                        spec = self.ocr_processor.extract_text_from_array(frame)
                        # Every OCR read feeds the branding counts, whether
                        # or not it ends up triggering a save, so the
                        # watermark is recognised as early as possible.
                        self._note_text(spec.get("text", ""))
                        if spec.get("has_text") and self._content_text(spec["text"]):
                            overlap = self._ocr_text_word_overlap(
                                spec["text"], last_saved_ocr_text,
                            )
                            if overlap < ocr_text_change_threshold:
                                should_save = True
                                save_reason = f"ocr_change ({overlap:.2f})"
                                # Stash the OCR result so we don't re-run it
                                # below when actually saving the frame.
                                self._cached_speculative_ocr = spec
                else:
                    should_save, save_reason = True, "first_frame"

                if should_save:
                    # ─── Perceptual-hash dedup (Phase 3 + 3b) ───────
                    # Check the candidate against every frame saved so far.
                    candidate_hash = extractor.compute_phash(frame)
                    candidate_hist = extractor.compact_histogram(frame)
                    dup_idx = -1
                    if dedup_hash_threshold >= 0 and saved_hashes:
                        near_idx, near_dist = extractor.nearest_hash(
                            candidate_hash, saved_hashes,
                        )
                        if near_dist <= dedup_hash_threshold:
                            dup_idx = near_idx
                        elif (
                            near_dist <= dedup_hash_threshold + GRAY_ZONE_BITS
                            and self.use_ocr and self.ocr_processor is not None
                        ):
                            # Gray zone: structure moved (e.g. a hand). Text
                            # decides when there is text, colour decides when
                            # there is not. See GRAY_ZONE_HIST_FLOOR for why
                            # the two signals are no longer weighted equally.
                            hist_sim = extractor.histogram_difference(
                                saved_hists[near_idx], candidate_hist,
                            )
                            if hist_sim >= GRAY_ZONE_HIST_FLOOR:
                                spec = getattr(self, "_cached_speculative_ocr", None)
                                if spec is None:
                                    spec = self.ocr_processor.extract_text_from_array(frame)
                                    # Keep for reuse if we end up saving anyway.
                                    self._cached_speculative_ocr = spec
                                matched_meta = self.frame_metadata[near_idx]
                                matched_text = self._content_text(
                                    matched_meta.get("ocr_text", "")
                                    if matched_meta.get("has_text") else ""
                                )
                                cand_text = self._content_text(
                                    spec["text"] if spec.get("has_text") else ""
                                )
                                if not matched_text and not cand_text:
                                    # Nothing written on either frame, so
                                    # colour is the only evidence and has to
                                    # clear the strict bar on its own.
                                    if hist_sim >= GRAY_ZONE_HIST_CORREL:
                                        dup_idx = near_idx
                                elif matched_text and cand_text and (
                                    self._ocr_text_word_overlap(cand_text, matched_text)
                                    >= ocr_text_change_threshold
                                ):
                                    # The same words are on screen. Trust
                                    # that over a colour shift caused by
                                    # something moving through the shot.
                                    dup_idx = near_idx

                    # OCR-aware exception: a banner/headline change flips
                    # only a few hash bits, so the hash may say "duplicate"
                    # while the on-screen TEXT genuinely changed. The
                    # ocr_change trigger already ran OCR on this frame —
                    # trust the text comparison over the hash.
                    if dup_idx >= 0 and save_reason.startswith("ocr_change"):
                        cached = getattr(self, "_cached_speculative_ocr", None)
                        matched_text = self.frame_metadata[dup_idx].get("ocr_text", "")
                        if cached is not None and self._ocr_text_word_overlap(
                            cached.get("text", ""), matched_text,
                        ) < ocr_text_change_threshold:
                            dup_idx = -1  # text differs → not a duplicate

                    if dup_idx >= 0:
                        # Duplicate: don't write a new file or re-run OCR.
                        # Extend the matched frame's on-screen spans so the
                        # indexer still attaches the audio spoken now.
                        matched = self.frame_metadata[dup_idx]
                        spans = matched.setdefault(
                            "spans",
                            [[matched["timestamp_sec"], matched["timestamp_sec"]]],
                        )
                        if current_time - spans[-1][1] <= span_merge_gap_sec:
                            spans[-1][1] = current_time
                        else:
                            spans.append([current_time, current_time])
                        duplicates_merged += 1

                        # Treat as a virtual save so the interval triggers
                        # and histogram baseline behave as if it were stored.
                        last_saved_frame = frame_count
                        if matched.get("has_text"):
                            last_saved_ocr_text = matched.get("ocr_text", "")
                        self._cached_speculative_ocr = None
                        prev_hist = extractor.calculate_histogram(frame)
                    else:
                        filename = f"frame_{saved_count:04d}.png"
                        filepath = os.path.join(output_folder, filename)
                        cv2.imwrite(filepath, frame)

                        ocr_result = {"text": "", "confidence": 0, "word_count": 0, "has_text": False}
                        # If the OCR-aware trigger just ran OCR on this frame,
                        # reuse that result instead of running OCR a second time.
                        cached = getattr(self, "_cached_speculative_ocr", None)
                        if cached is not None:
                            ocr_result = cached
                            self._cached_speculative_ocr = None
                        elif self.use_ocr and self.ocr_processor:
                            ocr_result = self.ocr_processor.extract_text(filepath)
                            self._note_text(ocr_result.get("text", ""))

                        self.frame_metadata.append({
                            "frame_number": saved_count,
                            "video_frame": frame_count,
                            "timestamp_sec": current_time,
                            "timestamp_str": str(timedelta(seconds=int(current_time))),
                            "file_path": filepath,
                            "save_reason": save_reason,
                            "spans": [[current_time, current_time]],
                            # Persisted so the retriever can enforce visual
                            # diversity without re-reading the image files.
                            "phash": extractor.phash_to_hex(candidate_hash),
                            "ocr_text": ocr_result["text"],
                            "ocr_confidence": ocr_result["confidence"],
                            "has_text": ocr_result["has_text"],
                            "word_count": ocr_result["word_count"],
                        })
                        saved_hashes.append(candidate_hash)
                        saved_hists.append(candidate_hist)
                        saved_count += 1
                        last_saved_frame = frame_count
                        # Remember this frame's OCR for the next OCR-aware comparison.
                        if ocr_result.get("has_text"):
                            last_saved_ocr_text = ocr_result["text"]
                        prev_hist = extractor.calculate_histogram(frame)

                prev_frame = frame.copy()
                if prev_hist is None:
                    prev_hist = extractor.calculate_histogram(frame)
                frame_count += 1

            cap.release()
            progress_bar.progress(1.0)
            status_text.text(
                f"✅ Extracted {saved_count} unique frames with OCR "
                f"({duplicates_merged} duplicate frames merged)"
            )
            self.extracted_frames_count = saved_count
            self.duplicates_merged = duplicates_merged
            return True, saved_count

        except Exception as e:
            st.error(f"❌ Frame extraction error: {e}")
            import traceback
            st.error(traceback.format_exc())
            return False, 0

    # ── Audio transcription ──────────────────────────────────
    def extract_audio_transcription(self, video_path: str) -> str:
        """Extract audio and transcribe via Whisper or Google SR.
        
        Also stores self.transcription_segments (list of dicts with
        start, end, text) for time-aligned retrieval.
        """
        self.transcription_segments = []

        try:
            from moviepy.editor import VideoFileClip
            video = VideoFileClip(video_path)
            if video.audio is None:
                return "No audio track found in video."

            audio_path = video_path.replace(".mp4", "_audio.wav")
            video.audio.write_audiofile(audio_path, verbose=False, logger=None)
            video.close()

            # Try Whisper first (WITH timestamps)
            try:
                import whisper
                # Whisper picks CUDA on its own when torch can see a device,
                # but it does so silently. Naming the device out loud is the
                # difference between knowing the GPU is being used and
                # assuming it, which matters when the same run takes 85
                # minutes on a CPU and a few on a GPU.
                device = "cpu"
                try:
                    import torch
                    if torch.cuda.is_available():
                        device = "cuda"
                except Exception:
                    pass
                st.info(f"🎤 Transcribing on {device.upper()}")
                model = whisper.load_model("base", device=device)
                result = model.transcribe(audio_path, fp16=(device == "cuda"))

                # Store segments with timestamps
                if "segments" in result:
                    self.transcription_segments = [
                        {
                            "start": seg["start"],
                            "end": seg["end"],
                            "text": seg["text"].strip(),
                        }
                        for seg in result["segments"]
                        if seg["text"].strip()
                    ]

                return result["text"]
            except ImportError:
                pass

            # Fallback to SpeechRecognition (no timestamps available)
            recognizer = sr.Recognizer()
            with sr.AudioFile(audio_path) as source:
                audio = recognizer.record(source)
                try:
                    return recognizer.recognize_google(audio)
                except sr.UnknownValueError:
                    return "Could not understand audio"
                except sr.RequestError as e:
                    return f"Speech recognition error: {e}"

        except Exception as e:
            return f"Audio extraction failed: {e}"

    # ── Text document generation ─────────────────────────────
    def generate_frame_text_documents(self, output_folder: str) -> Tuple[List[str], str]:
        """Create per-frame .txt files, a combined document, and JSON export."""
        doc_files = []
        text_folder = os.path.join(output_folder, "text_data")
        os.makedirs(text_folder, exist_ok=True)
        st.info("📝 Generating text documents for each frame...")

        for meta in self.frame_metadata:
            frame_doc = (
                f"{'=' * 80}\n"
                f"FRAME {meta['frame_number']:04d} - VIDEO FRAME CONTENT\n"
                f"{'=' * 80}\n\n"
                f"TIMESTAMP: {meta['timestamp_str']} ({meta['timestamp_sec']:.2f}s)\n"
                f"SCENE CHANGE REASON: {meta['save_reason']}\n"
                f"IMAGE FILE: {os.path.basename(meta['file_path'])}\n\n"
                f"{'-' * 80}\n"
                f"TEXT DETECTED ON SCREEN (OCR):\n"
                f"{'-' * 80}\n"
                f"{meta.get('ocr_text', 'No text detected') if meta.get('has_text') else '[No text detected]'}\n\n"
                f"OCR Confidence: {meta.get('ocr_confidence', 0):.2f} | "
                f"Words: {meta.get('word_count', 0)}\n"
                f"{'=' * 80}\n"
            )
            doc_path = os.path.join(text_folder, f"frame_{meta['frame_number']:04d}_content.txt")
            with open(doc_path, "w", encoding="utf-8") as f:
                f.write(frame_doc)
            doc_files.append(doc_path)

        # Combined document
        combined = (
            f"{'=' * 80}\n"
            f"COMBINED VIDEO TEXT CONTENT\n"
            f"{'=' * 80}\n"
            f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Total Frames: {len(self.frame_metadata)}\n"
            f"Frames with Text: {sum(1 for m in self.frame_metadata if m.get('has_text'))}\n"
            f"{'=' * 80}\n\n"
        )
        for meta in self.frame_metadata:
            if meta.get("has_text") and meta.get("ocr_text", "").strip():
                combined += (
                    f"[FRAME {meta['frame_number']:04d}] @ {meta['timestamp_str']}\n"
                    f"{meta['ocr_text']}\n\n"
                )
        combined_path = os.path.join(output_folder, "all_frames_text_content.txt")
        with open(combined_path, "w", encoding="utf-8") as f:
            f.write(combined)

        # JSON export
        json_export = {
            "total_frames": len(self.frame_metadata),
            "frames_with_text": sum(1 for m in self.frame_metadata if m.get("has_text")),
            "frames": [
                {
                    "frame_number": m["frame_number"],
                    "timestamp_sec": m["timestamp_sec"],
                    "timestamp_str": m["timestamp_str"],
                    "spans": m.get("spans", []),
                    "phash": m.get("phash", ""),
                    "has_text": m.get("has_text", False),
                    "ocr_text": m.get("ocr_text", ""),
                    "ocr_confidence": m.get("ocr_confidence", 0),
                    "word_count": m.get("word_count", 0),
                    "image_file": os.path.basename(m["file_path"]),
                }
                for m in self.frame_metadata
            ],
        }
        json_path = os.path.join(output_folder, "frames_data.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_export, f, indent=2, ensure_ascii=False)

        st.success(f"✅ Generated {len(doc_files)} text files + combined document")
        return doc_files, combined_path
