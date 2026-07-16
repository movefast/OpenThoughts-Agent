import importlib.util
import json
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "eval" / "local" / "assert_reasoning_history_forwarding.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("reasoning_history_audit", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_extract_forwarded_reasoning_requires_exact_prior_trace(tmp_path: Path) -> None:
    module = _load_module()
    debug = tmp_path / "round2.debug.json"
    debug.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "round one"},
                    {
                        "role": "assistant",
                        "content": "ACK",
                        "reasoning_content": "private trace",
                    },
                    {"role": "user", "content": "round two"},
                ]
            }
        ),
        encoding="utf-8",
    )

    result = module.audit_second_request(
        debug_path=debug,
        expected_reasoning="private trace",
    )

    assert result["matched"] is True
    assert result["forwarded_reasoning_chars"] == len("private trace")
    assert result["assistant_history_count"] == 1


def test_extract_forwarded_reasoning_fails_when_framework_drops_trace(
    tmp_path: Path,
) -> None:
    module = _load_module()
    debug = tmp_path / "round2.debug.json"
    debug.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "round one"},
                    {"role": "assistant", "content": "ACK"},
                    {"role": "user", "content": "round two"},
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="does not contain non-empty reasoning"):
        module.audit_second_request(
            debug_path=debug,
            expected_reasoning="private trace",
        )
