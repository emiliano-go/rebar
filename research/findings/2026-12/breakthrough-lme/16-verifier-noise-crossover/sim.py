#!/usr/bin/env python3
"""When does a second opinion help? (CPU, numpy + stdlib.)

Two boolean views of the same question with error rates p1, p2 and error
correlation rho (bivariate probit). The agreement gate answers when both views
agree and abstains otherwise. We compare the error rate on the agreed set with
the better single view.

Under independence the derivation is exact: agreement error < min(p1, p2) iff
the second view is better than chance (p2 < 0.5). Positive error correlation
makes the requirement stricter.
"""
import math
from statistics import NormalDist

import numpy as np

N = NormalDist()


def Phi(x):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2)))


def phi(x):
    return np.exp(-np.asarray(x) ** 2 / 2) / math.sqrt(2 * math.pi)


def joint_wrong(p1, p2, rho):
    """P(view1 wrong and view2 wrong), bivariate probit."""
    a, b = N.inv_cdf(1 - p1), N.inv_cdf(1 - p2)
    xs = np.linspace(a, 8, 4000)
    integrand = phi(xs) * (1 - Phi((b - rho * xs) / math.sqrt(1 - rho * rho)))
    return float(np.trapezoid(integrand, xs))


def agree_error(p1, p2, rho):
    p11 = joint_wrong(p1, p2, rho)          # both wrong
    q11 = joint_wrong(1 - p1, 1 - p2, rho)  # both right
    return p11 / (p11 + q11), p11 + q11


def main():
    print("p1 p2 rho agree_err best_single gain agree_share helps")
    for p1 in (0.2, 0.3, 0.4):
        for p2 in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            for rho in (0.0, 0.3):
                e, share = agree_error(p1, p2, rho)
                best = min(p1, p2)
                print("%.1f %.1f %.1f %.3f %.3f %+.3f %.3f %s"
                      % (p1, p2, rho, e, best, best - e, share, e < best))
    print("\nthreshold p2* where agreement stops beating the best view:")
    for p1 in (0.2, 0.3, 0.4):
        for rho in (0.0, 0.3):
            good = [p for p in np.linspace(0.01, 0.99, 197)
                    if agree_error(p1, p, rho)[0] < min(p1, p)]
            print("p1=%.1f rho=%.1f p2*=%s" % (p1, rho, max(good) if good else None))


if __name__ == "__main__":
    main()
