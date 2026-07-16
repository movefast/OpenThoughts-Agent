#!/usr/bin/env python3
"""
Local RL training runner.

Launches SkyRL reinforcement learning jobs on local GPUs without SLURM.
Designed for machines where we have exclusive access to GPUs and don't need
job scheduling.

Usage:
    python -m rl.local.run_rl \
        --rl_config terminal_bench.yaml \
        --train_data '["penfever/my-dataset"]' \
        --model_path Qwen/Qwen3-8B \
        --job_name my_rl_run \
        --gpus 4

    # Dry run to preview command
    python -m rl.local.run_rl \
        --rl_config terminal_bench.yaml \
        --train_data '["dataset"]' \
        --model_path Qwen/Qwen3-8B \
        --dry_run

Requirements:
    - RL environment must be set up (./hpc/setup_rl_env.sh)
    - SkyRL must be cloned ($SKYRL_HOME or ./SkyRL)
    - Ray must be available for distributed training
"""

from __future__ import annotations

import argparse
import ast
import os
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from hpc.launch_utils import PROJECT_ROOT as HPC_PROJECT_ROOT
from hpc.rl_config_utils import (
    parse_rl_config,
    build_skyrl_hydra_args,
    get_skyrl_command_preview,
)
from hpc.rl_launch_utils import (
    check_rl_environment,
    resolve_rl_train_data,
    compute_num_inference_engines,
    derive_skyrl_export_path,
)


@dataclass
class LocalRLConfig:
    """Configuration for local RL training."""

    rl_config_path: str
    job_name: str
    model_path: str
    train_data: List[str] = field(default_factory=list)
    val_data: List[str] = field(default_factory=list)
    experiments_dir: str = "experiments"
    gpus: int = 4
    cpus: int = 0  # 0 = auto-detect
    # Multi-node placement. num_nodes=1 (default) preserves the single-node
    # local-Ray behavior exactly. num_nodes>1 is used by the iris GPU launcher
    # (rl/cloud/launch_rl_iris.py), where an external controller has already
    # bootstrapped one cross-node Ray cluster and exported RAY_ADDRESS — this
    # runner then ATTACHES to it instead of starting a local cluster, and
    # gpus_per_node drives the SkyRL placement (policy/ref num_nodes,
    # num_inference_engines).
    num_nodes: int = 1
    gpus_per_node: int = 0  # 0 = use `gpus` (single-node case)
    ray_port: int = 6379
    master_port: int = 12345
    skyrl_overrides: List[str] = field(default_factory=list)
    dry_run: bool = False
    # Literal-token capture + controller ingress (opencode RL literal bridge). All
    # default-off so the driver launch is byte-identical to today when unset. On the
    # iris path the launcher forwards these from --record_literal / --ingress_mode /
    # --ingress-host. See _run_driver.
    record_literal: bool = False
    ingress_mode: str = "direct"  # "direct" | "controller"
    ingress_host: Optional[str] = None
    # Auto-derived
    tensor_parallel_size: int = 1


class LocalRLRunner:
    """Runs RL training on local GPUs without SLURM.

    This is a lightweight wrapper that:
    1. Starts a local Ray cluster
    2. Configures the environment for SkyRL
    3. Executes SkyRL training
    """

    def __init__(self, config: LocalRLConfig):
        self.config = config
        self._processes: List[subprocess.Popen] = []
        self._ray_started = False

    def setup(self) -> None:
        """Validate configuration and set up directories."""
        # Check RL environment
        rl_env = check_rl_environment()
        if rl_env:
            print(f"RL environment found: {rl_env}")
            self.rl_env_path = rl_env
        else:
            print("\n" + "=" * 60)
            print("WARNING: RL environment not found!")
            print("The RL environment is required for SkyRL training.")
            print("Create it with: ./hpc/setup_rl_env.sh")
            print("Or set DCFT_RL_ENV to point to an existing environment.")
            print("=" * 60 + "\n")
            self.rl_env_path = None

        # Check SKYRL_HOME
        skyrl_home = os.environ.get("SKYRL_HOME")
        if not skyrl_home:
            # Try common locations
            candidates = [
                PROJECT_ROOT / "SkyRL",
                Path.home() / "SkyRL",
            ]
            for candidate in candidates:
                if candidate.exists():
                    skyrl_home = str(candidate)
                    os.environ["SKYRL_HOME"] = skyrl_home
                    break

        if skyrl_home and Path(skyrl_home).exists():
            print(f"SkyRL home: {skyrl_home}")
            # Add to PYTHONPATH
            skyrl_train = os.path.join(skyrl_home, "skyrl-train")
            if skyrl_train not in sys.path:
                sys.path.insert(0, skyrl_train)
            pythonpath = os.environ.get("PYTHONPATH", "")
            if skyrl_train not in pythonpath:
                os.environ["PYTHONPATH"] = f"{skyrl_train}:{pythonpath}"
        else:
            print("\nWARNING: SKYRL_HOME not found!")
            print("Clone SkyRL or set SKYRL_HOME environment variable.")

        # Set up experiments directory
        experiments_dir = Path(self.config.experiments_dir).expanduser().resolve()
        experiments_dir.mkdir(parents=True, exist_ok=True)
        self.config.experiments_dir = str(experiments_dir)

        # Auto-detect CPUs if not specified
        if self.config.cpus <= 0:
            self.config.cpus = os.cpu_count() or 16

        # Set up signal handlers
        self._setup_signal_handlers()

    def _setup_signal_handlers(self) -> None:
        """Set up signal handlers for graceful shutdown."""
        def handle_signal(signum, _frame):
            print(f"\nSignal {signum} received; shutting down...", file=sys.stderr)
            self.cleanup()
            sys.exit(1)

        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

    def cleanup(self) -> None:
        """Clean up Ray and any running processes."""
        for proc in self._processes:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

        if self._ray_started:
            try:
                import ray
                ray.shutdown()
                print("Ray cluster shut down.")
            except Exception:
                pass

    def print_banner(self) -> None:
        """Print startup banner."""
        print("=== Local RL Training Runner ===")
        print(f"  Job Name: {self.config.job_name}")
        print(f"  RL Config: {self.config.rl_config_path}")
        print(f"  Model: {self.config.model_path}")
        print(f"  GPUs: {self.config.gpus}")
        print(f"  Train Data: {self.config.train_data}")
        print(f"  Experiments Dir: {self.config.experiments_dir}")
        print("================================")

    def run(self) -> int:
        """Execute the RL training job.

        Returns:
            Exit code (0 for success)
        """
        self.print_banner()

        # Parse RL config
        parsed = parse_rl_config(
            self.config.rl_config_path,
            model_override=self.config.model_path,
        )
        print(f"Loaded RL config: {parsed.config_path}")
        self.config.tensor_parallel_size = parsed.tensor_parallel_size

        # Resolve train data (extract HF datasets to local directories)
        if self.config.train_data:
            print(f"\nResolving train_data: {self.config.train_data}")
            resolved_train = resolve_rl_train_data(self.config.train_data)
            self.config.train_data = resolved_train
            print(f"Resolved train_data: {resolved_train}")

        # Build experiment args dict (mimics exp_args from HPC launcher)
        exp_args = self._build_exp_args()

        # Build Hydra args using shared utility
        # Create a minimal HPC-like object for the builder
        hpc_stub = _LocalHPCStub(
            gpus_per_node=self.config.gpus,
            cpus_per_node=self.config.cpus,
        )
        hydra_args = build_skyrl_hydra_args(parsed, exp_args, hpc_stub)

        # Add CLI overrides
        if self.config.skyrl_overrides:
            hydra_args.extend(self.config.skyrl_overrides)

        if self.config.dry_run:
            print("\n[DRY RUN] Would execute SkyRL with:")
            print(get_skyrl_command_preview(parsed.entrypoint, hydra_args))
            return 0

        # Set up environment
        self._setup_environment(exp_args)

        # Start Ray and run SkyRL
        return self._run_with_ray(parsed.entrypoint, hydra_args)

    def _gpus_per_node(self) -> int:
        """GPUs per node, defaulting to total `gpus` for the single-node case."""
        return self.config.gpus_per_node or self.config.gpus

    def _build_exp_args(self) -> Dict[str, Any]:
        """Build exp_args dict mimicking HPC launcher."""
        return {
            "job_name": self.config.job_name,
            "experiments_dir": self.config.experiments_dir,
            "model_path": self.config.model_path,
            "train_data": self.config.train_data,
            "val_data": self.config.val_data,
            "num_nodes": self.config.num_nodes,
            "gpus_per_node": self._gpus_per_node(),
            "cpus_per_node": self.config.cpus,
            "tensor_parallel_size": self.config.tensor_parallel_size,
            "ray_port": self.config.ray_port,
            "master_port": self.config.master_port,
        }

    def _setup_environment(self, exp_args: Dict[str, Any]) -> None:
        """Configure environment variables for RL training."""
        # Tensor parallelism and inference engines
        os.environ["TENSOR_PARALLEL_SIZE"] = str(self.config.tensor_parallel_size)
        os.environ["NUM_INFERENCE_ENGINES"] = str(
            compute_num_inference_engines(
                self.config.num_nodes,
                self._gpus_per_node(),
                self.config.tensor_parallel_size,
            )
        )
        os.environ["POLICY_NUM_NODES"] = str(self.config.num_nodes)

        # Export path
        export_path = derive_skyrl_export_path(
            self.config.experiments_dir,
            self.config.job_name,
        )
        os.environ["SKYRL_EXPORT_PATH"] = export_path

        # vLLM settings
        os.environ["VLLM_USE_V1"] = "1"

        # WandB directory
        wandb_dir = os.path.join(self.config.experiments_dir, "wandb")
        os.makedirs(wandb_dir, exist_ok=True)
        os.environ["WANDB_DIR"] = wandb_dir

        # CUDA settings. Only pin visibility in the single-node local case; on a
        # multi-node Ray cluster each node's task already sees its own 8 GPUs and
        # Ray/SkyRL place workers per-node, so pinning here would be wrong.
        if self.config.num_nodes <= 1:
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in range(self.config.gpus)))

        print("\nEnvironment configured:")
        print(f"  TENSOR_PARALLEL_SIZE={os.environ['TENSOR_PARALLEL_SIZE']}")
        print(f"  NUM_INFERENCE_ENGINES={os.environ['NUM_INFERENCE_ENGINES']}")
        print(f"  SKYRL_EXPORT_PATH={export_path}")
        print(f"  WANDB_DIR={wandb_dir}")

    def _run_with_ray(self, entrypoint: str, hydra_args: List[str]) -> int:
        """Start (or attach to) a Ray cluster and run SkyRL.

        Two modes:
        - Multi-node attach: when RAY_ADDRESS is already set in the environment
          (the iris GPU controller bootstrapped one cross-node Ray cluster and
          exported it), skip ``ray.init`` here and let the SkyRL entrypoint's
          own ``ray.init()`` attach to that cluster. This is the path the
          multi-node iris launcher takes.
        - Single-node local: start a local Ray cluster spanning this node's GPUs
          (unchanged default behavior).
        """
        # Externally-managed Ray: a controller already stood up the cluster and
        # exported RAY_ADDRESS. SkyRL's initialize_ray() calls bare ray.init(),
        # which honors RAY_ADDRESS — so we run the driver directly without
        # touching Ray. This is the iris path for BOTH 1-node and multi-node:
        # start_rl_iris_controller.py always starts a Ray head (even on a
        # single-node slice) and exports RAY_ADDRESS. We must NOT call our own
        # ray.init(num_cpus=, num_gpus=) here — connecting to an existing
        # cluster forbids passing num_cpus/num_gpus (raises ValueError).
        # The old `and num_nodes > 1` guard wrongly excluded the 1-node iris
        # slice, which then crashed in the local ray.init() below.
        external_ray = bool(os.environ.get("RAY_ADDRESS"))
        if external_ray:
            print(f"\nAttaching to external Ray cluster at {os.environ['RAY_ADDRESS']} "
                  f"(num_nodes={self.config.num_nodes}, gpus_per_node={self._gpus_per_node()})")
            return self._run_driver(entrypoint, hydra_args)

        try:
            import ray
        except ImportError:
            print("ERROR: Ray not installed. Activate the RL environment first.")
            print("  source ./hpc/activate_rl_env.sh")
            return 1

        # Start local Ray cluster
        print(f"\nStarting local Ray cluster with {self.config.gpus} GPUs...")
        ray.init(
            num_cpus=self.config.cpus,
            num_gpus=self.config.gpus,
            include_dashboard=False,
        )
        self._ray_started = True

        os.environ["RAY_ADDRESS"] = ray.get_runtime_context().gcs_address
        print(f"Ray cluster ready at {os.environ['RAY_ADDRESS']}")

        try:
            return self._run_driver(entrypoint, hydra_args)
        finally:
            ray.shutdown()
            self._ray_started = False

    def _run_driver(self, entrypoint: str, hydra_args: List[str]) -> int:
        """Launch the SkyRL driver, optionally behind a co-located RecordProxy.

        Default (``record_literal`` off): calls :meth:`_run_skyrl` directly — the launch
        is byte-identical to before (no proxy, no env mutation). This is the iris port of
        the SLURM ``RLJobRunner`` literal wiring (hpc/rl_launch_utils.py:1792-1936).

        ``record_literal`` on: co-locate harbor's ``RecordProxy`` in front of the served
        vLLM (localhost:8000) via :func:`maybe_serve_literal_proxy`, which ALSO publishes
        ``OTAGENT_LITERAL_LOG_PATH`` (the shared log the MarinSkyRL correlation glue reads)
        for the whole run. The proxy binds ``0.0.0.0`` so an off-cluster Daytona sandbox
        can reach it at the pod's routable ``IRIS_ADVERTISE_HOST``. Then route the agent:

        - ``ingress_mode == "controller"``: register the co-located proxy port with the
          iris controller under ``ENDPOINT_ACCESS_LINK``, mint a scoped capability token,
          and point the agent's ``OPENAI_BASE_URL`` (what opencode bakes into its
          ``opencode.json`` provider baseURL) at the ``/proxy/t/<token>/.../v1`` capability
          URL — so opencode↔vLLM traffic flows THROUGH the proxy and is captured.
        - ``ingress_mode == "direct"``: point ``OPENAI_BASE_URL`` at the proxy on the pod's
          routable host directly (for a cluster whose task port is externally reachable).

        The proxy + controller registration are held open for the whole SkyRL run and torn
        down on exit. Requires an in-cluster iris task for controller mode (rank-0 driver).
        """
        if not self.config.record_literal:
            return self._run_skyrl(entrypoint, hydra_args)

        from hpc.literal_proxy_utils import (
            DEFAULT_LITERAL_PROXY_PORT,
            maybe_serve_literal_proxy,
        )

        _RL_VLLM_LOCAL = "http://localhost:8000/v1"
        # host=0.0.0.0: the RecordProxy must be reachable from an off-node/off-cluster
        # client (the Daytona sandbox via controller ingress), not just loopback.
        with maybe_serve_literal_proxy(
            self.config.record_literal,
            _RL_VLLM_LOCAL,
            experiments_dir=self.config.experiments_dir,
            job_name=self.config.job_name,
            host="0.0.0.0",
        ):
            if self.config.ingress_mode == "controller":
                from hpc.ingress_utils import (
                    capability_api_base,
                    controller_registration_plan,
                    inject_ingress_agent_key,
                    register_controller_endpoint,
                )

                if not self.config.ingress_host:
                    raise ValueError(
                        "--ingress_mode controller requires --ingress-host "
                        "(the public controller-ingress host, e.g. iris.oa.dev)."
                    )
                endpoint_name, register_address = controller_registration_plan(
                    self.config.job_name,
                    record_literal=self.config.record_literal,
                    proxy_port=DEFAULT_LITERAL_PROXY_PORT,
                )
                registration = register_controller_endpoint(
                    endpoint_name, register_address
                )
                try:
                    # Mint the capability api_base AFTER register (the mint resolves
                    # the just-registered endpoint). opencode reads OPENAI_BASE_URL;
                    # HARBOR_MODEL_ENDPOINT is set for parity with the SLURM path
                    # (harbor Chat agents / terminus read it).
                    api_base = capability_api_base(
                        self.config.ingress_host, endpoint_name
                    )
                    os.environ["OPENAI_BASE_URL"] = api_base
                    os.environ["HARBOR_MODEL_ENDPOINT"] = api_base
                    injected = inject_ingress_agent_key()
                    print(
                        f"[run_rl] ingress_mode=controller record_literal="
                        f"{self.config.record_literal}: registered {endpoint_name} -> "
                        f"{register_address} (id={registration.endpoint_id}); "
                        f"OPENAI_BASE_URL=/proxy/t/<token>/{endpoint_name}/v1 "
                        f"(dummy key injected={injected})",
                        flush=True,
                    )
                    return self._run_skyrl(entrypoint, hydra_args)
                finally:
                    registration.close()
            else:
                # direct: the agent reaches the co-located proxy at the pod's routable
                # host (mirrors how the raw vLLM port is reached directly today).
                from hpc.ingress_utils import (
                    controller_upstream_address,
                    inject_ingress_agent_key,
                )

                proxy_base = (
                    controller_upstream_address(DEFAULT_LITERAL_PROXY_PORT) + "/v1"
                )
                os.environ["OPENAI_BASE_URL"] = proxy_base
                os.environ["HARBOR_MODEL_ENDPOINT"] = proxy_base
                inject_ingress_agent_key()
                print(
                    f"[run_rl] record_literal (direct): OPENAI_BASE_URL={proxy_base}",
                    flush=True,
                )
                return self._run_skyrl(entrypoint, hydra_args)

    def _run_skyrl(self, entrypoint: str, hydra_args: List[str]) -> int:
        """Execute SkyRL training."""
        # Determine Python executable
        if self.rl_env_path:
            python_exe = str(self.rl_env_path / "bin" / "python")
        else:
            python_exe = sys.executable

        cmd = [python_exe, "-m", entrypoint] + hydra_args

        print(f"\nRunning SkyRL:")
        print(f"  Entrypoint: {entrypoint}")
        print(f"  Args: {len(hydra_args)} Hydra arguments")

        # Change to SKYRL_HOME/skyrl-train if available
        skyrl_home = os.environ.get("SKYRL_HOME")
        cwd = None
        if skyrl_home:
            cwd = os.path.join(skyrl_home, "skyrl-train")
            if os.path.isdir(cwd):
                print(f"  Working dir: {cwd}")
            else:
                cwd = None

        print(f"\nCommand: {' '.join(cmd[:3])} [... {len(cmd)-3} more args]")
        sys.stdout.flush()

        # GAP E#2 (opencode-rl-literal-interceptor): on the record_literal path,
        # prepend a dedicated sitecustomize dir to the skyrl subprocess PYTHONPATH so
        # the child interpreter does a guarded early `import accelerate.big_modeling`
        # (at interpreter startup, before main_tbench/main_base's first
        # `from transformers import ...`) — breaking an order-sensitive accelerate
        # circular import that only fires in this full opencode-RL launch context.
        # Scoped to the child env only (os.environ untouched); flag-off
        # (record_literal off) stays byte-identical.
        if self.config.record_literal:
            child_env = os.environ.copy()
            sitecustomize_dir = str(
                (Path(__file__).resolve().parent / "_skyrl_sitecustomize")
            )
            existing_pp = child_env.get("PYTHONPATH", "")
            child_env["PYTHONPATH"] = (
                f"{sitecustomize_dir}{os.pathsep}{existing_pp}"
                if existing_pp
                else sitecustomize_dir
            )
            # GAP E#2 diagnostic: confirm the child env is wired (sitecustomize dir on
            # PYTHONPATH + file present) and report whether the PARENT already imported
            # accelerate (a parent-side partial import would be the earlier trigger the
            # child pre-import can't undo). Loud, one line, cheap.
            print(
                f"[run_rl][GAP-E2] child PYTHONPATH[0]={child_env['PYTHONPATH'].split(os.pathsep)[0]!r} "
                f"sitecustomize_exists="
                f"{os.path.isfile(os.path.join(sitecustomize_dir, 'sitecustomize.py'))} "
                f"parent_accel_in_modules={'accelerate' in sys.modules} "
                f"parent_bigmod_in_modules={'accelerate.big_modeling' in sys.modules}",
                flush=True,
            )
            proc = subprocess.Popen(cmd, cwd=cwd, env=child_env)
        else:
            proc = subprocess.Popen(cmd, cwd=cwd)
        self._processes.append(proc)
        return proc.wait()


@dataclass
class _LocalHPCStub:
    """Minimal HPC-like object for build_skyrl_hydra_args compatibility."""
    gpus_per_node: int = 4
    cpus_per_node: int = 48
    name: str = "local"

    def get_module_commands(self) -> str:
        return "# No module commands for local execution"

    @property
    def conda_activate(self) -> str:
        return "# No conda activation for local execution"

    @property
    def dotenv_filename(self) -> str:
        return "local.env"

    @property
    def needs_ssh_tunnel(self) -> bool:
        return False


def parse_list_arg(value: str) -> List[str]:
    """Parse a list argument from CLI (JSON or Python literal)."""
    if not value:
        return []
    try:
        # Try JSON/Python literal
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return parsed
        return [str(parsed)]
    except (ValueError, SyntaxError):
        # Treat as single value
        return [value]


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for local RL runner."""
    parser = argparse.ArgumentParser(
        description="Run RL training on local GPUs using SkyRL.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required arguments
    parser.add_argument(
        "--rl_config",
        required=True,
        help="Path to SkyRL config YAML (e.g., terminal_bench.yaml).",
    )
    parser.add_argument("--rl-config", dest="rl_config", help=argparse.SUPPRESS)

    parser.add_argument(
        "--model_path",
        required=True,
        help="Model path or HuggingFace ID (e.g., Qwen/Qwen3-8B).",
    )
    parser.add_argument("--model-path", dest="model_path", help=argparse.SUPPRESS)

    parser.add_argument(
        "--job_name",
        required=True,
        help="Name for this training job.",
    )
    parser.add_argument("--job-name", dest="job_name", help=argparse.SUPPRESS)

    # Data arguments
    parser.add_argument(
        "--train_data",
        default="[]",
        help="Training data paths as JSON list (e.g., '[\"org/dataset\"]').",
    )
    parser.add_argument("--train-data", dest="train_data", help=argparse.SUPPRESS)

    parser.add_argument(
        "--val_data",
        default="[]",
        help="Validation data paths as JSON list.",
    )
    parser.add_argument("--val-data", dest="val_data", help=argparse.SUPPRESS)

    # Resource arguments
    parser.add_argument(
        "--gpus",
        type=int,
        default=4,
        help="Number of GPUs to use.",
    )

    parser.add_argument(
        "--cpus",
        type=int,
        default=0,
        help="Number of CPUs (0 = auto-detect).",
    )

    parser.add_argument(
        "--num_nodes",
        type=int,
        default=1,
        help="Number of nodes (default 1 = single-node local Ray). >1 attaches to "
             "an external Ray cluster via RAY_ADDRESS (used by the iris GPU launcher).",
    )
    parser.add_argument("--num-nodes", dest="num_nodes", help=argparse.SUPPRESS)

    parser.add_argument(
        "--gpus_per_node",
        type=int,
        default=0,
        help="GPUs per node (0 = use --gpus; set for multi-node placement).",
    )
    parser.add_argument("--gpus-per-node", dest="gpus_per_node", help=argparse.SUPPRESS)

    # Network arguments
    parser.add_argument(
        "--ray_port",
        type=int,
        default=6379,
        help="Port for Ray cluster.",
    )
    parser.add_argument("--ray-port", dest="ray_port", help=argparse.SUPPRESS)

    parser.add_argument(
        "--master_port",
        type=int,
        default=12345,
        help="Master port for distributed training.",
    )
    parser.add_argument("--master-port", dest="master_port", help=argparse.SUPPRESS)

    # Override arguments
    parser.add_argument(
        "--skyrl_override",
        action="append",
        default=[],
        help="SkyRL Hydra override (can be specified multiple times).",
    )
    parser.add_argument("--skyrl-override", dest="skyrl_override", action="append", help=argparse.SUPPRESS)

    # Path arguments
    parser.add_argument(
        "--experiments_dir",
        default=str(PROJECT_ROOT / "experiments"),
        help="Directory for experiment outputs.",
    )
    parser.add_argument("--experiments-dir", dest="experiments_dir", help=argparse.SUPPRESS)

    # Control arguments
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print configuration and command without running.",
    )
    parser.add_argument("--dry-run", dest="dry_run", action="store_true", help=argparse.SUPPRESS)

    # Literal-token capture + controller ingress (opencode RL literal bridge). All
    # default-off -> the driver launch is byte-identical when unset. Forwarded by the
    # iris launcher (rl/cloud/launch_rl_iris.py). See LocalRLRunner._run_driver.
    parser.add_argument(
        "--record_literal", "--record-literal", dest="record_literal",
        action="store_true", default=False,
        help="Co-locate harbor's RecordProxy in front of the served vLLM and publish "
             "OTAGENT_LITERAL_LOG_PATH for the MarinSkyRL correlation glue.",
    )
    parser.add_argument(
        "--ingress_mode", "--ingress-mode", dest="ingress_mode",
        choices=("direct", "controller"), default="direct",
        help="'direct' (default) or 'controller' (register the co-located upstream with "
             "the iris controller + route the agent through a capability URL).",
    )
    parser.add_argument(
        "--ingress-host", "--ingress_host", dest="ingress_host", default=None,
        help="Public controller-ingress host for --ingress_mode controller.",
    )

    return parser


def main() -> None:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    # Parse list arguments
    train_data = parse_list_arg(args.train_data)
    val_data = parse_list_arg(args.val_data)

    # Collect overrides (handle both underscore and hyphen versions)
    skyrl_overrides = args.skyrl_override or []

    config = LocalRLConfig(
        rl_config_path=args.rl_config,
        job_name=args.job_name,
        model_path=args.model_path,
        train_data=train_data,
        val_data=val_data,
        experiments_dir=args.experiments_dir,
        gpus=args.gpus,
        cpus=args.cpus,
        num_nodes=int(args.num_nodes),
        gpus_per_node=int(args.gpus_per_node),
        ray_port=args.ray_port,
        master_port=args.master_port,
        skyrl_overrides=skyrl_overrides,
        dry_run=args.dry_run,
        record_literal=args.record_literal,
        ingress_mode=args.ingress_mode,
        ingress_host=args.ingress_host,
    )

    runner = LocalRLRunner(config)
    runner.setup()
    sys.exit(runner.run())


if __name__ == "__main__":
    main()
