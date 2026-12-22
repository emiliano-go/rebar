"""Small demo module used by the Daily-100 fixtures."""


class Retry:
    """Retry an operation with exponential backoff."""

    def __init__(self, attempts=3, base=0.1):
        self.attempts = attempts
        self.base = base

    def delay(self, attempt):
        """Seconds to wait before the given attempt (0-based)."""
        return self.base * (2 ** attempt)


def add(a, b):
    """Return the sum of a and b."""
    return a + b


def multiply(a, b):
    """Return the product of a and b."""
    return a * b


def main():
    r = Retry(attempts=4)
    print([r.delay(i) for i in range(r.attempts)])
    print(add(2, 3), multiply(2, 3))


if __name__ == "__main__":
    main()
