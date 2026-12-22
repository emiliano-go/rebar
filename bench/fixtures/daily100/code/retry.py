"""A tiny retry helper with backoff and jitter."""
import random
import time


def backoff(attempt, base=0.2, cap=30.0):
    """Exponential backoff in seconds, capped."""
    delay = min(cap, base * (2 ** attempt))
    return delay


def with_jitter(delay):
    """Spread retries so many clients do not retry at once."""
    return delay * (0.5 + random.random() / 2)


def retry_call(fn, attempts=5, base=0.2, cap=30.0, sleep=time.sleep):
    """Call fn until it succeeds, sleeping between attempts."""
    last = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # the caller decides what is retryable
            last = exc
            sleep(with_jitter(backoff(attempt, base, cap)))
    raise last
