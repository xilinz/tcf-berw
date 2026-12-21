import os, sys
import tempfile

# Isolate numerical tests from the user's persistent cache, including workers.
_test_cache = tempfile.TemporaryDirectory(prefix="tcf-berw-tests-")
os.environ["TCF_BERW_POLE_CACHE"] = _test_cache.name
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(os.path.dirname(ROOT), "data") if not os.path.isdir(os.path.join(ROOT, "data")) else os.path.join(ROOT, "data")
