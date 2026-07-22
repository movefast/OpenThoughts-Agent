#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from harbor.llms.chat import Chat
from harbor.llms.lite_llm import LiteLLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a real two-call Harbor/vLLM probe and assert that the second "
            "request carries the first response's non-empty reasoning_content."
        )
    )
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-info-json", required=True)
    parser.add_argument("--llm-call-kwargs-json", required=True)
    parser.add_argument(
        "--contract",
        choices=("qwen36-preserved", "glm47-preserved"),
        default="qwen36-preserved",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_json_object(raw: str, *, name: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} is invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _messages_from_debug(debug: dict[str, Any]) -> list[dict[str, Any]]:
    messages = debug.get("messages")
    if not isinstance(messages, list):
        messages = debug.get("input")
    if not isinstance(messages, list):
        raise RuntimeError("second API debug record has no messages/input list")
    return [message for message in messages if isinstance(message, dict)]


def _chat_template_kwargs_from_debug(debug: dict[str, Any]) -> dict[str, Any]:
    candidates = [
        (
            (debug.get("optional_params") or {}).get("extra_body") or {}
        ).get("chat_template_kwargs"),
        (debug.get("extra_body") or {}).get("chat_template_kwargs"),
        (
            ((debug.get("additional_args") or {}).get("complete_input_dict") or {})
        ).get("chat_template_kwargs"),
    ]
    for candidate in candidates:
        if isinstance(candidate, dict):
            return candidate
    raise RuntimeError(
        "second API debug record has no chat_template_kwargs for the actual request"
    )


def audit_second_request(
    *,
    debug_path: Path,
    expected_reasoning: str,
    contract: str = "qwen36-preserved",
) -> dict[str, Any]:
    if not expected_reasoning.strip():
        raise RuntimeError("first response reasoning is empty")
    try:
        debug = json.loads(debug_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read second API debug record: {exc}") from exc
    if not isinstance(debug, dict):
        raise RuntimeError("second API debug record must be a JSON object")

    messages = _messages_from_debug(debug)
    assistant_history = [
        message for message in messages if message.get("role") == "assistant"
    ]
    forwarded = [
        message.get("reasoning_content")
        for message in assistant_history
        if isinstance(message.get("reasoning_content"), str)
        and message["reasoning_content"].strip()
    ]
    if not forwarded:
        raise RuntimeError(
            "second API request does not contain non-empty reasoning_content "
            "in assistant history"
        )
    if forwarded[-1] != expected_reasoning:
        raise RuntimeError(
            "second API request reasoning_content does not exactly match the "
            "first response"
        )

    chat_template_kwargs = _chat_template_kwargs_from_debug(debug)
    if chat_template_kwargs.get("enable_thinking") is not True:
        raise RuntimeError(
            "second API request must include enable_thinking=true"
        )
    if contract == "qwen36-preserved":
        if chat_template_kwargs.get("preserve_thinking") is not True:
            raise RuntimeError(
                "second API request must include preserve_thinking=true"
            )
        expected_template_kwargs = {
            "enable_thinking": True,
            "preserve_thinking": True,
        }
    elif contract == "glm47-preserved":
        if chat_template_kwargs.get("clear_thinking") is not False:
            raise RuntimeError(
                "second API request must include clear_thinking=false"
            )
        expected_template_kwargs = {
            "enable_thinking": True,
            "clear_thinking": False,
        }
    else:
        raise ValueError(f"unsupported reasoning-history contract: {contract}")

    return {
        "matched": True,
        "thinking_contract": contract,
        "message_count": len(messages),
        "assistant_history_count": len(assistant_history),
        "forwarded_reasoning_chars": len(forwarded[-1]),
        "forwarded_reasoning_sha256": hashlib.sha256(
            forwarded[-1].encode("utf-8")
        ).hexdigest(),
        "chat_template_kwargs": expected_template_kwargs,
    }


async def run_probe(
    *,
    api_base: str,
    model: str,
    model_info: dict[str, Any],
    llm_call_kwargs: dict[str, Any],
    contract: str,
    output: Path,
) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    round_one_debug = output.with_name("reasoning_history_probe_round1.debug.json")
    round_two_debug = output.with_name("reasoning_history_probe_round2.debug.json")

    call_kwargs = dict(llm_call_kwargs)
    configured_max_tokens = call_kwargs.get("max_tokens", 2048)
    if not isinstance(configured_max_tokens, int) or isinstance(
        configured_max_tokens, bool
    ):
        raise ValueError("llm_call_kwargs.max_tokens must be an integer")
    call_kwargs["max_tokens"] = min(max(configured_max_tokens, 1), 2048)

    llm = LiteLLM(
        model_name=f"hosted_vllm/{model}",
        api_base=api_base,
        model_info=model_info,
        temperature=0.0,
    )
    chat = Chat(llm, interleaved_thinking=True)
    first = await chat.chat(
        "Think briefly about the token 17, then answer exactly FIRST_ACK.",
        logging_path=round_one_debug,
        **call_kwargs,
    )
    reasoning = first.reasoning_content or ""
    if not reasoning.strip():
        raise RuntimeError(
            "first API response has no non-empty reasoning_content; cannot "
            "verify history forwarding"
        )

    second = await chat.chat(
        "Without repeating the earlier analysis, answer exactly SECOND_ACK.",
        logging_path=round_two_debug,
        **call_kwargs,
    )
    request_audit = audit_second_request(
        debug_path=round_two_debug,
        expected_reasoning=reasoning,
        contract=contract,
    )
    result = {
        "schema_version": "reasoning_history_forwarding_audit_v1",
        "passes": True,
        "model": model,
        "api_base": api_base,
        "thinking_contract": contract,
        "first_reasoning_nonempty": True,
        "first_reasoning_chars": len(reasoning),
        "first_reasoning_sha256": hashlib.sha256(
            reasoning.encode("utf-8")
        ).hexdigest(),
        "second_response_received": second is not None,
        "second_request": request_audit,
        "round_one_debug": str(round_one_debug),
        "round_two_debug": str(round_two_debug),
    }
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    return result


def main() -> int:
    args = parse_args()
    model_info = load_json_object(args.model_info_json, name="--model-info-json")
    call_kwargs = load_json_object(
        args.llm_call_kwargs_json, name="--llm-call-kwargs-json"
    )
    result = asyncio.run(
        run_probe(
            api_base=args.api_base,
            model=args.model,
            model_info=model_info,
            llm_call_kwargs=call_kwargs,
            contract=args.contract,
            output=args.output,
        )
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
