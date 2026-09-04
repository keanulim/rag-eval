"""Small retry helper for judge-model rate limits (Gemini 429s), so a long
audit run doesn't die on a transient quota hiccup partway through.
"""
import time
from typing import Callable, TypeVar

T = TypeVar("T")


def with_backoff(fn: Callable[[], T], *, max_attempts: int = 4, base_delay: float = 15.0) -> T:
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as e:
            is_rate_limit = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
            if not is_rate_limit or attempt == max_attempts - 1:
                raise
            delay = base_delay * (2**attempt)
            print(f"    rate limited, retrying in {delay:.0f}s (attempt {attempt + 1}/{max_attempts})...")
            time.sleep(delay)
    raise RuntimeError("unreachable")
