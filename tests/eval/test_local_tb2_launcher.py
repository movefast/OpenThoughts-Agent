import os
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = REPO_ROOT / "eval" / "local" / "run_tb2_local_checkpoint.sbatch"


def _write_fake_vllm(path: Path) -> None:
    path.write_text(
        """#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "serve" && "${2:-}" == "--help=swap-space" ]]; then
  cat "${FAKE_VLLM_SWAP_HELP}"
  exit 0
fi

if [[ "${1:-}" == "serve" && "${2:-}" == "--help=data-parallel-size" ]]; then
  printf "Arguments matching 'data-parallel-size':\\n  --data-parallel-size DATA_PARALLEL_SIZE\\n"
  exit 0
fi

if [[ "${1:-}" == "serve" && "${2:-}" == "--help" ]]; then
  cat "${FAKE_VLLM_GENERAL_HELP}"
  exit 0
fi

for arg in "$@"; do
  printf '%s\\0' "$arg"
done > "${FAKE_VLLM_ARGV}"
exit 2
""",
        encoding="utf-8",
    )
    path.chmod(0o755)


def _write_fake_docker(path: Path) -> None:
    path.write_text(
        """#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  run)
    for arg in "$@"; do
      printf '%s\\0' "$arg"
    done > "${FAKE_DOCKER_ARGV}"
    printf 'fake-container-id\\n'
    ;;
  inspect)
    printf 'true\\n'
    ;;
  logs)
    exit 0
    ;;
  rm)
    exit 0
    ;;
  *)
    printf 'unexpected fake docker command: %s\\n' "$*" >&2
    exit 2
    ;;
esac
""",
        encoding="utf-8",
    )
    path.chmod(0o755)


def _run_launcher_with_fake_vllm(
    tmp_path: Path,
    swap_help_text: str,
    extra_env: dict[str, str] | None = None,
    adapter_rank: int | None = None,
) -> list[str]:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    if adapter_rank is not None:
        checkpoint.joinpath("adapter_config.json").write_text(
            json.dumps(
                {
                    "base_model_name_or_path": str(tmp_path / "base-model"),
                    "r": adapter_rank,
                }
            ),
            encoding="utf-8",
        )

    fake_vllm = tmp_path / "vllm"
    argv_log = tmp_path / "vllm_argv.bin"
    swap_help = tmp_path / "swap_help.txt"
    general_help = tmp_path / "general_help.txt"
    result_root = tmp_path / "result"
    _write_fake_vllm(fake_vllm)
    swap_help.write_text(swap_help_text, encoding="utf-8")
    general_help.write_text("usage: vllm serve [model_tag] [options]\n", encoding="utf-8")

    env = os.environ.copy()
    env.update(
        {
            "CHECKPOINT_PATH": str(checkpoint),
            "RESULT_ROOT": str(result_root),
            "JOBS_DIR": str(result_root / "harbor_jobs"),
            "OPEN_THOUGHTS_ROOT": str(REPO_ROOT),
            "PYTHON_BIN": sys.executable,
            "HARBOR_BIN": "/bin/true",
            "VLLM_BIN": str(fake_vllm),
            "FAKE_VLLM_ARGV": str(argv_log),
            "FAKE_VLLM_SWAP_HELP": str(swap_help),
            "FAKE_VLLM_GENERAL_HELP": str(general_help),
            "GPU_IDS": "0,1,2,3,4,5,6,7",
            "SWAP_SPACE": "32",
            "LIMIT_MM_PER_PROMPT": '{"image":0,"video":0}',
            "MAX_MODEL_LEN": "32768",
            "MAX_OUTPUT_TOKENS": "8192",
            "PROACTIVE_SUMMARIZATION_THRESHOLD": "4096",
            "VLLM_READY_TIMEOUT_SECONDS": "0",
            "DC_AGENT_SECRET_ENV": "",
        }
    )
    if extra_env:
        env.update(extra_env)

    subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )

    raw = argv_log.read_bytes()
    return [part.decode("utf-8") for part in raw.split(b"\0") if part]


def _run_launcher_with_fake_sglang(
    tmp_path: Path,
    *,
    adapter_only: bool = False,
    extra_env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    if adapter_only:
        checkpoint.joinpath("adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": str(tmp_path / "base-model")}),
            encoding="utf-8",
        )
    else:
        checkpoint.joinpath("config.json").write_text("{}\n", encoding="utf-8")

    fake_docker = tmp_path / "docker"
    argv_log = tmp_path / "docker_argv.bin"
    result_root = tmp_path / "result"
    _write_fake_docker(fake_docker)

    env = {
        **os.environ,
        "CHECKPOINT_PATH": str(checkpoint),
        "RESULT_ROOT": str(result_root),
        "JOBS_DIR": str(result_root / "harbor_jobs"),
        "OPEN_THOUGHTS_ROOT": str(REPO_ROOT),
        "PYTHON_BIN": sys.executable,
        "HARBOR_BIN": "/bin/true",
        "SERVING_BACKEND": "sglang",
        "SGLANG_DOCKER_BIN": str(fake_docker),
        "FAKE_DOCKER_ARGV": str(argv_log),
        "GPU_IDS": "0,1,2,3,4,5,6,7",
        "MAX_MODEL_LEN": "32768",
        "MAX_OUTPUT_TOKENS": "8192",
        "PROACTIVE_SUMMARIZATION_THRESHOLD": "4096",
        "SERVER_READY_TIMEOUT_SECONDS": "0",
        "DC_AGENT_SECRET_ENV": "",
    }
    if extra_env:
        env.update(extra_env)

    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )
    if not argv_log.exists():
        return result, []
    raw = argv_log.read_bytes()
    return result, [part.decode("utf-8") for part in raw.split(b"\0") if part]


def test_omits_swap_space_when_vllm_serve_does_not_support_it(tmp_path: Path) -> None:
    argv = _run_launcher_with_fake_vllm(
        tmp_path,
        "No group or arguments matching 'swap-space'.\n",
    )

    assert "--swap-space" not in argv
    assert argv[argv.index("--tensor-parallel-size") + 1] == "8"
    assert "--limit-mm-per-prompt" in argv


def test_keeps_swap_space_when_vllm_serve_supports_it(tmp_path: Path) -> None:
    argv = _run_launcher_with_fake_vllm(
        tmp_path,
        "Arguments matching 'swap-space':\n  --swap-space SWAP_SPACE\n",
    )

    assert argv[argv.index("--swap-space") + 1] == "32"
    assert argv[argv.index("--tensor-parallel-size") + 1] == "8"


def test_data_parallel_size_splits_visible_gpus_when_tp_size_unset(tmp_path: Path) -> None:
    argv = _run_launcher_with_fake_vllm(
        tmp_path,
        "No group or arguments matching 'swap-space'.\n",
        {"DATA_PARALLEL_SIZE": "4"},
    )

    assert argv[argv.index("--tensor-parallel-size") + 1] == "2"
    assert argv[argv.index("--data-parallel-size") + 1] == "4"


def test_lora_launcher_passes_explicit_max_lora_rank(tmp_path: Path) -> None:
    argv = _run_launcher_with_fake_vllm(
        tmp_path,
        "No group or arguments matching 'swap-space'.\n",
        {"MAX_LORA_RANK": "64"},
        adapter_rank=64,
    )

    assert argv[argv.index("--max-lora-rank") + 1] == "64"


def test_sglang_launcher_uses_full_checkpoint_without_lora_flags(
    tmp_path: Path,
) -> None:
    result, argv = _run_launcher_with_fake_sglang(tmp_path)

    assert result.returncode == 1
    assert argv[0] == "run"
    assert "lmsysorg/sglang:v0.5.14-cu130-runtime" in argv
    command = argv[-1]
    assert "python3 -m pip install -q distro" in command
    assert "python3 -m sglang.launch_server" in command
    assert "--tp-size 8" in command
    assert "--context-length 32768" in command
    assert "--reasoning-parser qwen3" in command
    assert "--max-running-requests 8" in command
    assert "--language-only" in command
    assert "--enable-lora" not in command
    assert "--lora-modules" not in command


def test_sglang_launcher_passes_glm_reasoning_and_tool_parsers(
    tmp_path: Path,
) -> None:
    result, argv = _run_launcher_with_fake_sglang(
        tmp_path,
        extra_env={
            "REASONING_PARSER": "glm45",
            "TOOL_CALL_PARSER": "glm47",
            "REASONING_HISTORY_CONTRACT": "glm47-preserved",
        },
    )

    assert result.returncode == 1
    command = argv[-1]
    assert "--reasoning-parser glm45" in command
    assert "--tool-call-parser glm47" in command
    manifest = json.loads((tmp_path / "result" / "run_manifest.json").read_text())
    assert manifest["REASONING_PARSER"] == "glm45"
    assert manifest["TOOL_CALL_PARSER"] == "glm47"
    assert manifest["REASONING_HISTORY_CONTRACT"] == "glm47-preserved"


def test_sglang_docker_uses_slurm_physical_gpu_allowlist(tmp_path: Path) -> None:
    result, argv = _run_launcher_with_fake_sglang(
        tmp_path,
        extra_env={
            "SLURM_JOB_ID": "150",
            "SLURM_JOB_GPUS": "4,5,6,7",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            "GPU_IDS": "0,1,2,3",
            "TP_SIZE": "4",
        },
    )

    assert result.returncode == 1
    assert argv[argv.index("--gpus") + 1] == '"device=4,5,6,7"'
    assert "--gpus all" not in " ".join(argv)
    assert not any(arg.startswith("CUDA_VISIBLE_DEVICES=") for arg in argv)
    manifest = json.loads((tmp_path / "result" / "run_manifest.json").read_text())
    assert manifest["GPU_IDS"] == "0,1,2,3"
    assert manifest["SLURM_JOB_GPUS"] == "4,5,6,7"
    assert manifest["DOCKER_GPU_IDS"] == "4,5,6,7"


def test_sglang_docker_fails_closed_without_slurm_physical_gpu_ids(
    tmp_path: Path,
) -> None:
    result, argv = _run_launcher_with_fake_sglang(
        tmp_path,
        extra_env={
            "SLURM_JOB_ID": "150",
            "SLURM_JOB_GPUS": "",
            "SLURM_STEP_GPUS": "",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            "GPU_IDS": "0,1,2,3",
            "TP_SIZE": "4",
        },
    )

    assert result.returncode == 2
    assert not argv
    assert "physical Docker GPU IDs are unavailable" in result.stdout


def test_sglang_launcher_rejects_adapter_only_checkpoint(tmp_path: Path) -> None:
    result, argv = _run_launcher_with_fake_sglang(tmp_path, adapter_only=True)

    assert result.returncode == 2
    assert not argv
    assert "SGLang serving requires a merged full checkpoint" in result.stdout


def test_rejects_invalid_harbor_source_checkout(tmp_path: Path) -> None:
    invalid_source = tmp_path / "not-harbor"
    invalid_source.mkdir()

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "CHECKPOINT_PATH": str(checkpoint),
            "RESULT_ROOT": str(tmp_path / "result"),
            "OPEN_THOUGHTS_ROOT": str(REPO_ROOT),
            "PYTHON_BIN": sys.executable,
            "HARBOR_BIN": "/bin/true",
            "HARBOR_SOURCE_ROOT": str(invalid_source),
            "VLLM_BIN": "/bin/true",
            "DC_AGENT_SECRET_ENV": "",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 2
    assert "Harbor source checkout is invalid" in result.stdout


def test_rejects_invalid_harbor_environment_lifecycle(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()

    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "CHECKPOINT_PATH": str(checkpoint),
            "HARBOR_DELETE_ENVIRONMENT": "sometimes",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 2
    assert "HARBOR_DELETE_ENVIRONMENT must be true or false" in result.stdout


def test_harbor_lifecycle_is_explicit_and_cache_preserving_by_default() -> None:
    launcher = LAUNCHER.read_text(encoding="utf-8")

    assert 'HARBOR_DELETE_ENVIRONMENT="${HARBOR_DELETE_ENVIRONMENT:-false}"' in launcher
    assert 'HARBOR_LIFECYCLE_ARGS+=(--no-delete)' in launcher
    assert 'HARBOR_LIFECYCLE_ARGS+=(--delete)' in launcher
    assert '"HARBOR_DELETE_ENVIRONMENT",' in launcher


def test_harbor_extra_compose_is_optional_fail_closed_and_audited(
    tmp_path: Path,
) -> None:
    launcher = LAUNCHER.read_text(encoding="utf-8")

    assert (
        'HARBOR_EXTRA_DOCKER_COMPOSE="${HARBOR_EXTRA_DOCKER_COMPOSE:-}"'
        in launcher
    )
    assert (
        'HARBOR_ENVIRONMENT_ARGS+=(\n'
        '    --extra-docker-compose "${HARBOR_EXTRA_DOCKER_COMPOSE}"\n'
        "  )"
        in launcher
    )
    assert '"HARBOR_EXTRA_DOCKER_COMPOSE",' in launcher

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "CHECKPOINT_PATH": str(checkpoint),
            "HARBOR_EXTRA_DOCKER_COMPOSE": str(tmp_path / "missing.yaml"),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 2
    assert "HARBOR_EXTRA_DOCKER_COMPOSE is not readable" in result.stdout


def test_explicit_empty_dataset_is_preserved_for_local_task_path() -> None:
    launcher = LAUNCHER.read_text(encoding="utf-8")

    assert 'DATASET="${DATASET-terminal-bench@2.0}"' in launcher
    assert 'TASK_PATH="${TASK_PATH:-}"' in launcher


def test_local_task_discovery_count_mismatch_fails_before_server(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    checkpoint.joinpath("config.json").write_text("{}\n", encoding="utf-8")
    task_root = tmp_path / "tasks"
    for name, conflicting in (("valid-task", False), ("invalid-task", True)):
        task = task_root / name
        (task / "environment").mkdir(parents=True)
        (task / "environment" / "Dockerfile").write_text(
            "FROM ubuntu:22.04\n", encoding="utf-8"
        )
        (task / "instruction.md").write_text("Do the task.\n", encoding="utf-8")
        (task / "tests").mkdir()
        (task / "tests" / "test.sh").write_text(
            "#!/bin/sh\nexit 1\n", encoding="utf-8"
        )
        resource_fields = (
            'memory = "2G"\nmemory_mb = 4096\n'
            if conflicting
            else "memory_mb = 4096\n"
        )
        (task / "task.toml").write_text(
            'version = "1.0"\n\n'
            "[metadata]\n"
            'category = "fixture"\n\n'
            "[verifier]\n"
            "timeout_sec = 900.0\n\n"
            "[agent]\n"
            "timeout_sec = 900.0\n\n"
            "[environment]\n"
            f"{resource_fields}",
            encoding="utf-8",
        )
    fake_docker = tmp_path / "docker"
    argv_log = tmp_path / "docker_argv.bin"
    _write_fake_docker(fake_docker)
    result_root = tmp_path / "result"

    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "CHECKPOINT_PATH": str(checkpoint),
            "RESULT_ROOT": str(result_root),
            "JOBS_DIR": str(result_root / "harbor_jobs"),
            "OPEN_THOUGHTS_ROOT": str(REPO_ROOT),
            "PYTHON_BIN": sys.executable,
            "HARBOR_BIN": "/bin/true",
            "SERVING_BACKEND": "sglang",
            "SGLANG_DOCKER_BIN": str(fake_docker),
            "FAKE_DOCKER_ARGV": str(argv_log),
            "GPU_IDS": "0,1,2,3,4,5,6,7",
            "DATASET": "",
            "TASK_PATH": str(task_root),
            "EXPECTED_TASK_COUNT": "2",
            "MAX_MODEL_LEN": "32768",
            "MAX_OUTPUT_TOKENS": "8192",
            "PROACTIVE_SUMMARIZATION_THRESHOLD": "4096",
            "DC_AGENT_SECRET_ENV": "",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 2
    assert "Harbor discovered 1 local tasks; expected 2" in result.stdout
    assert not argv_log.exists()
    report = json.loads(
        (result_root / "task_discovery_preflight.json").read_text(encoding="utf-8")
    )
    assert report["discovered_count"] == 1
    assert report["invalid_task_names"] == ["invalid-task"]


def test_reasoning_history_transport_has_unambiguous_public_name() -> None:
    launcher = LAUNCHER.read_text(encoding="utf-8")

    assert (
        'FORWARD_REASONING_HISTORY="${FORWARD_REASONING_HISTORY:-false}"'
        in launcher
    )
    assert (
        '--agent-kwarg "interleaved_thinking=${FORWARD_REASONING_HISTORY}"'
        in launcher
    )
    assert '"FORWARD_REASONING_HISTORY",' in launcher


def test_run_manifest_records_serving_backend() -> None:
    launcher = LAUNCHER.read_text(encoding="utf-8")

    assert 'SERVING_BACKEND="${SERVING_BACKEND:-vllm}"' in launcher
    assert '"SERVING_BACKEND",' in launcher
    assert '"SGLANG_IMAGE",' in launcher


def test_reasoning_history_assertion_requires_forwarding(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()

    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "CHECKPOINT_PATH": str(checkpoint),
            "FORWARD_REASONING_HISTORY": "false",
            "ASSERT_FORWARDED_REASONING_HISTORY": "true",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 2
    assert (
        "ASSERT_FORWARDED_REASONING_HISTORY=true requires "
        "FORWARD_REASONING_HISTORY=true"
    ) in result.stdout


def test_reasoning_history_flags_reject_non_boolean_values(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()

    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "CHECKPOINT_PATH": str(checkpoint),
            "FORWARD_REASONING_HISTORY": "sometimes",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 2
    assert "FORWARD_REASONING_HISTORY must be true or false" in result.stdout


def test_reasoning_history_contract_rejects_unknown_profile(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "CHECKPOINT_PATH": str(checkpoint),
            "REASONING_HISTORY_CONTRACT": "unknown",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 2
    assert "REASONING_HISTORY_CONTRACT must be" in result.stdout


def test_reasoning_contract_probe_only_requires_both_audits(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "CHECKPOINT_PATH": str(checkpoint),
            "REASONING_CONTRACT_PROBE_ONLY": "true",
            "REASONING_MODEL_CONTRACT_PROFILE": "glm47-preserved",
            "ASSERT_FORWARDED_REASONING_HISTORY": "false",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 2
    assert "requires ASSERT_FORWARDED_REASONING_HISTORY=true" in result.stdout


def test_reasoning_model_contract_profile_rejects_unknown_value(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "CHECKPOINT_PATH": str(checkpoint),
            "REASONING_MODEL_CONTRACT_PROFILE": "unknown",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 2
    assert "REASONING_MODEL_CONTRACT_PROFILE must be empty" in result.stdout
