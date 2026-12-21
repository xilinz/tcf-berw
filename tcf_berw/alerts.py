"""Warnings for inputs the package accepts but has not validated (untested L, energy window, extrapolation, ...).

    import warnings, tcf_berw as tb
    warnings.filterwarnings("ignore", category=tb.TCFBERWWarning)      # silence them all
    warnings.filterwarnings("ignore", category=tb.ExtrapolationWarning) # only the out-of-window ones

ExtrapolationWarning (K, band or phase shift requested outside the energies the levels constrain) is shown on EVERY
call, not only the first time Python sees the message; the others follow Python's default (once per message and
place).  Both point at the line of your code that made the request.
"""
import os
import sys
import warnings

_PKG = os.path.dirname(os.path.abspath(__file__))


class TCFBERWWarning(UserWarning):
    """An input or request outside the validated range: the calculation proceeds; check the result."""


class ExtrapolationWarning(TCFBERWWarning):
    """K(E) requested outside the energies of the levels used: extrapolated, not covered by the band."""


warnings.filterwarnings("always", category=ExtrapolationWarning)   # a user filter added later takes precedence


def warn(msg, stacklevel=3, category=TCFBERWWarning):
    """Issue msg as a TCFBERWWarning (silence all with warnings.simplefilter("ignore", tcf_berw.TCFBERWWarning)),
    attributed to the first caller outside the package."""
    if sys.version_info >= (3, 12):
        warnings.warn(msg, category, skip_file_prefixes=(_PKG,))
    else:                                    # same attribution: count the frames inside the package
        f, level = sys._getframe(0), 1         # stacklevel 1 is this function
        while f is not None and os.path.abspath(f.f_code.co_filename).startswith(_PKG):
            f, level = f.f_back, level + 1
        warnings.warn(msg, category, stacklevel=level)
