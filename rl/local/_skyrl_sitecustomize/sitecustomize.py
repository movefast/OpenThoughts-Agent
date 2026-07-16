# GAP E#2 (opencode-rl-literal-interceptor): break an order-sensitive accelerate
# circular import that only fires in the full opencode-RL launch context of the
# run_rl-spawned main_tbench subprocess (main_tbench:12 -> main_base:7
# `from transformers import AutoTokenizer` -> accelerate/utils/bnb.py:29 ->
# accelerate.big_modeling partially-initialized cycle). Python auto-imports
# `sitecustomize` at interpreter startup, BEFORE main_tbench/main_base run, hence
# before the first transformers import. A guarded early import of
# `accelerate.big_modeling` reliably breaks the cycle at import-level (ARM_C/F/I).
#
# LOUD (stderr) so the smoke log decisively tells us: (1) whether this sitecustomize
# is even loaded on the child (if NOT: PYTHONPATH prepend / sync issue), and (2)
# whether the pre-import SUCCEEDS or itself hits the cycle in the real launch context
# (if it FAILS here, a pre-import at ANY level is insufficient -> the trigger is an
# env-conditional accelerate branch, dumped below). The try/except keeps it a no-op
# in any context where accelerate is absent/unusable.
import os as _os
import sys as _sys

_ACCEL_ENV = {
    _k: _os.environ.get(_k)
    for _k in (
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        "ACCELERATE_USE_BITSANDBYTES",
        "BNB_CUDA_VERSION",
        "CONDA_PREFIX",
        "ACCELERATE_DISABLE_RICH",
    )
}
print(
    f"[sitecustomize GAP E#2] loaded pid={_os.getpid()} "
    f"accel_in_modules={'accelerate' in _sys.modules} "
    f"bigmod_in_modules={'accelerate.big_modeling' in _sys.modules} "
    f"pythonpath0={(_os.environ.get('PYTHONPATH','').split(_os.pathsep) or [''])[0]!r} "
    f"accel_env={_ACCEL_ENV}",
    file=_sys.stderr,
    flush=True,
)
try:
    import accelerate.big_modeling  # noqa: F401

    print(
        "[sitecustomize GAP E#2] accelerate.big_modeling pre-import OK",
        file=_sys.stderr,
        flush=True,
    )
except Exception as _e:  # noqa: BLE001
    import traceback as _tb

    print(
        f"[sitecustomize GAP E#2] accelerate.big_modeling pre-import FAILED: "
        f"{type(_e).__name__}: {_e}",
        file=_sys.stderr,
        flush=True,
    )
    _tb.print_exc()
