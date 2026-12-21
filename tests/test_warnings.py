"""ExtrapolationWarning is shown on every call (not deduplicated) and attributed to the caller's line."""
import warnings
import tcf_berw as tb
from tcf_berw.alerts import warn, ExtrapolationWarning


def test_extrapolation_warning_every_call():
    with warnings.catch_warnings(record=True) as W:
        warnings.filterwarnings("always", category=ExtrapolationWarning)   # as installed by the package
        for _ in range(3):
            warn("same message", category=ExtrapolationWarning)
    assert len(W) == 3 and all(w.filename == __file__ for w in W)


def test_user_filter_wins():
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=tb.TCFBERWWarning)
        warn("silenced", category=ExtrapolationWarning)
    assert len(W) == 0


def test_chebyshev_continues_outside_interval():
    """T_n beyond [-1, 1] is the polynomial's continuation (it was clipped until 2026-09-29, freezing K(E))."""
    import numpy as np
    from numpy.polynomial import chebyshev as C
    from tcf_berw.core.chebyshev import _cheb_T
    x = np.linspace(-1.3, 1.3, 27)
    for n in range(17):
        ref = C.chebval(x, [0] * n + [1])
        assert np.max(np.abs(_cheb_T(n, x) - ref) / np.maximum(1, np.abs(ref))) < 1e-13
