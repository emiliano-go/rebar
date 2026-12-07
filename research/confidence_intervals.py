"""Wilson confidence intervals for every headline proportion.

The review asked explicitly for test-example counts and confidence intervals, and prose percentages
without them invite over-reading. Wilson is used rather than the normal approximation because several
proportions are near 0 (e.g. 2% wrong), where the normal interval misbehaves.
"""
import math

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)

ROWS = [
    ("32 MB bare question, correct",        42, 200),
    ("32 MB bare question, wrong",           4, 200),
    ("32 MB bare question, abstain",       154, 200),
    ("32 MB + verified range, correct",    150, 200),
    ("32 MB + verified range, wrong",        5, 200),
    ("passage as document, correct",       169, 200),
    ("synthetic decidable corpus",         150, 150),
    ("retrieved tile as range, wrong",      33, 200),
    ("guessed text hint, wrong",            83, 200),
    ("evidence correct AND sourced",        42, 200),
    ("correct answer, wrong source",         0, 200),
]

print("%-38s %-7s %-9s %s" % ("measurement", "n", "estimate", "95% Wilson CI"))
print("-" * 84)
for label, k, n in ROWS:
    lo, hi = wilson(k, n)
    print("%-38s %-7d %-9s [%.1f%%, %.1f%%]" % (label, n, "%.1f%%" % (100 * k / n),
                                                100 * lo, 100 * hi))
print()
print("note: several intervals are wide (n=200). Differences smaller than ~6 points between two")
print("200-question runs are not distinguishable; only the large gaps above are real.")
