"""
utils/rate_limiter.py - API rate limiting with exponential backoff.

Prevents 429 (rate limit exceeded) errors by throttling requests
and retrying automatically when limits are hit.
"""

import time
import streamlit as st


class APIRateLimiter:
    """
    Rate limiter to avoid API rate limit errors.
    Implements exponential backoff and request throttling.
    """

    def __init__(self, requests_per_minute: int = 15, min_delay: float = 0.5):
        self.requests_per_minute = requests_per_minute
        self.min_delay = min_delay
        self.last_request_time = 0
        self.request_count = 0
        self.window_start = time.time()

    def wait_if_needed(self):
        """Wait if we're approaching the rate limit."""
        current_time = time.time()

        # Reset window if a minute has passed
        if current_time - self.window_start >= 60:
            self.request_count = 0
            self.window_start = current_time

        # If approaching limit, wait
        if self.request_count >= self.requests_per_minute:
            sleep_time = 60 - (current_time - self.window_start) + 1
            if sleep_time > 0:
                st.info(f"⏳ Rate limit protection: waiting {sleep_time:.1f}s...")
                time.sleep(sleep_time)
                self.request_count = 0
                self.window_start = time.time()

        # Minimum delay between requests
        elapsed = current_time - self.last_request_time
        if elapsed < self.min_delay:
            time.sleep(self.min_delay - elapsed)

        self.last_request_time = time.time()
        self.request_count += 1

    def call_with_retry(self, func, max_retries: int = 3, *args, **kwargs):
        """Call a function with retry logic for rate limit errors."""
        for attempt in range(max_retries):
            try:
                self.wait_if_needed()
                return func(*args, **kwargs)
            except Exception as e:
                error_str = str(e).lower()
                if "rate" in error_str or "429" in error_str or "quota" in error_str:
                    wait_time = (2 ** attempt) * 5
                    st.warning(
                        f"⚠️ Rate limit hit. Waiting {wait_time}s "
                        f"before retry {attempt + 1}/{max_retries}..."
                    )
                    time.sleep(wait_time)
                else:
                    raise e
        raise Exception(f"Max retries ({max_retries}) exceeded")
