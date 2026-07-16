# GAP E#2 (opencode-rl-literal-interceptor): break an order-sensitive accelerate
# circular import that only fires in the full opencode-RL launch context of the
# run_rl-spawned main_tbench subprocess (main_tbench:12 -> main_base:7
# `from transformers import AutoTokenizer` -> accelerate/utils/bnb.py:29 ->
# accelerate.big_modeling partially-initialized cycle). Python auto-imports
# `sitecustomize` at interpreter startup, BEFORE main_tbench/main_base run, hence
# before the first transformers import. A guarded early import of
# `accelerate.big_modeling` reliably breaks the cycle (proven ARM_C/F/I). The
# try/except makes it a no-op in any context where accelerate is absent/unusable,
# so it can never break a non-accelerate interpreter.
try:
    import accelerate.big_modeling  # noqa: F401
except Exception:
    pass
