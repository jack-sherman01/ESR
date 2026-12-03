"""Exact one-sided binomial intervals. No normal/Wilson approximation."""
from math import isfinite


def exact_interval(k, n, alpha=.05):
    """Return separate one-sided (1-alpha) bounds, not a two-sided 1-alpha CI."""
    if type(k) is not int or type(n) is not int or not 0 <= k <= n or not 0 < alpha < 1:
        raise ValueError('binomial counts and alpha are invalid')
    if not n:
        return {'estimate': None, 'lower': 0., 'upper': 1., 'k': k, 'n': n,
                'alpha': alpha, 'status': 'NO_EVIDENCE'}
    from scipy.stats import beta
    return dict(estimate=k/n, lower=0. if k == 0 else float(beta.ppf(alpha,k,n-k+1)),
                upper=1. if k == n else float(beta.ppf(1-alpha,k+1,n-k)),
                k=k, n=n, alpha=alpha, status='KNOWN')


def finite_number(value):
    return type(value) in (int, float) and isfinite(value)
