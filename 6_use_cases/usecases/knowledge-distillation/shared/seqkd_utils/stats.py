"""The two statistics every rate in the notebook is quoted with."""

import math


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion. Every rate in this notebook is measured on a few
    hundred examples at most, so a bare point estimate invites overclaiming."""
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z**2 / n
    centre = (p + z**2 / (2*n)) / d
    half = z * math.sqrt(p*(1-p)/n + z**2/(4*n**2)) / d
    return (max(0.0, centre-half), min(1.0, centre+half))


def sign_test(wins, losses):
    """Two-sided exact binomial on paired wins vs. losses, ties discarded. This is also McNemar's
    exact test when the pairs are keep/reject decisions. Unpaired confidence intervals throw the
    pairing away and are far too wide at the sample sizes here; scipy is not a dependency and
    math.comb is exact, so the test is computed directly."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
