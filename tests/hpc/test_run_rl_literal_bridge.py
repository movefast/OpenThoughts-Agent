"""GAP A real-path: the iris RL driver (rl/local/run_rl.py) must co-locate the
RecordProxy + publish OTAGENT_LITERAL_LOG_PATH + route the agent through the proxy.

The literal wiring previously existed ONLY in the SLURM ``RLJobRunner``
(hpc/rl_launch_utils.py:1792-1936); the iris path (controller -> run_rl.py -> SkyRL
driver) had ZERO references, so on iris no proxy started, OTAGENT_LITERAL_LOG_PATH was
never set, and the MarinSkyRL correlation glue read None -> correlation no-op'd. These
tests drive the REAL ``LocalRLRunner._run_driver`` and the REAL
``maybe_serve_literal_proxy`` (only the socket-binding ``serve_record_proxy`` and the
in-cluster iris RPCs are stubbed — mirroring tests/hpc/test_literal_proxy.py), so a
regression that drops the proxy co-location / env publish / routing is caught, not mocked.

Run:
    .venv/bin/python -m pytest tests/hpc/test_run_rl_literal_bridge.py -v
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hpc import ingress_utils as iu  # noqa: E402
from hpc import literal_proxy_utils as lp  # noqa: E402
from hpc.literal_proxy_utils import LITERAL_LOG_PATH_ENV  # noqa: E402
from rl.local.run_rl import LocalRLConfig, LocalRLRunner  # noqa: E402

_CAP_URL = "https://iris.oa.dev/proxy/t/tok123/otagent-smoke/v1"


@pytest.fixture
def clean_env(monkeypatch):
    # Ensure a pristine baseline so restore/no-set assertions are meaningful.
    for var in (LITERAL_LOG_PATH_ENV, "OPENAI_BASE_URL", "HARBOR_MODEL_ENDPOINT"):
        monkeypatch.delenv(var, raising=False)
    yield


def _runner(tmp_path, **overrides):
    cfg = LocalRLConfig(
        rl_config_path="hpc/skyrl_yaml/iris/smoke.yaml",
        job_name="smoke",
        model_path="Qwen/Qwen3-8B",
        experiments_dir=str(tmp_path),
        **overrides,
    )
    return LocalRLRunner(cfg)


def _stub_proxy(monkeypatch):
    """Replace ONLY the socket-binding serve_record_proxy; the REAL
    maybe_serve_literal_proxy still runs (token mint + OTAGENT_LITERAL_LOG_PATH publish)."""

    @contextlib.contextmanager
    def _fake_serve(upstream, log_path, **kwargs):
        yield lp.literal_proxy_endpoint(kwargs.get("host", "127.0.0.1"), kwargs.get("port", lp.DEFAULT_LITERAL_PROXY_PORT))

    monkeypatch.setattr(lp, "serve_record_proxy", _fake_serve)


def _stub_controller(monkeypatch):
    """Stub the in-cluster iris register/mint RPCs (no live controller in CI)."""
    closed = {"n": 0}

    def _fake_register(endpoint_name, address, **kwargs):
        return iu.ControllerEndpointRegistration(
            endpoint_id="ep-fake-1",
            _close=lambda: closed.__setitem__("n", closed["n"] + 1),
        )

    monkeypatch.setattr(iu, "register_controller_endpoint", _fake_register)
    monkeypatch.setattr(iu, "capability_api_base", lambda host, name, **kw: _CAP_URL)
    return closed


def test_flag_off_is_byte_identical(tmp_path, clean_env, monkeypatch):
    """record_literal off -> _run_driver calls _run_skyrl directly, starts no proxy,
    mutates no endpoint env (the G0 parity proof for the iris driver)."""
    def _boom(*a, **k):
        raise AssertionError("serve_record_proxy must NOT be called when record_literal off")

    monkeypatch.setattr(lp, "serve_record_proxy", _boom)

    seen = {}
    runner = _runner(tmp_path)  # record_literal defaults False

    def _spy_skyrl(entrypoint, hydra_args):
        seen["called"] = True
        seen["literal"] = os.environ.get(LITERAL_LOG_PATH_ENV)
        seen["base"] = os.environ.get("OPENAI_BASE_URL")
        return 0

    monkeypatch.setattr(runner, "_run_skyrl", _spy_skyrl)
    assert runner._run_driver("entry", []) == 0
    assert seen["called"] is True
    assert seen["literal"] is None
    assert seen["base"] is None


def test_controller_mode_colocates_proxy_publishes_env_and_routes(tmp_path, clean_env, monkeypatch):
    """record_literal + ingress_mode=controller: proxy co-located (OTAGENT_LITERAL_LOG_PATH
    published), agent routed via the capability URL (OPENAI_BASE_URL), endpoint registered
    then closed, env restored on exit."""
    _stub_proxy(monkeypatch)
    closed = _stub_controller(monkeypatch)

    runner = _runner(
        tmp_path, record_literal=True, ingress_mode="controller", ingress_host="iris.oa.dev"
    )

    at_call = {}

    def _spy_skyrl(entrypoint, hydra_args):
        at_call["literal"] = os.environ.get(LITERAL_LOG_PATH_ENV)
        at_call["base"] = os.environ.get("OPENAI_BASE_URL")
        at_call["harbor"] = os.environ.get("HARBOR_MODEL_ENDPOINT")
        at_call["dummy"] = os.environ.get("OPENCODE_DUMMY_KEY")
        return 0

    monkeypatch.setattr(runner, "_run_skyrl", _spy_skyrl)
    assert runner._run_driver("entry", []) == 0

    # Proxy co-located + log path published for the correlation glue.
    assert at_call["literal"] is not None
    assert at_call["literal"].endswith("_literal.jsonl")
    # Agent routed through the controller-ingress capability URL (what opencode bakes
    # into opencode.json baseURL); HARBOR_MODEL_ENDPOINT set for SLURM parity.
    assert at_call["base"] == _CAP_URL
    assert at_call["harbor"] == _CAP_URL
    # inert sandbox key injected.
    assert at_call["dummy"] == iu.DUMMY_API_KEY
    # registration closed on exit; the published log-path env restored (unset).
    assert closed["n"] == 1
    assert os.environ.get(LITERAL_LOG_PATH_ENV) is None


def test_controller_mode_requires_ingress_host(tmp_path, clean_env, monkeypatch):
    _stub_proxy(monkeypatch)
    _stub_controller(monkeypatch)
    runner = _runner(tmp_path, record_literal=True, ingress_mode="controller", ingress_host=None)
    monkeypatch.setattr(runner, "_run_skyrl", lambda *a, **k: 0)
    with pytest.raises(ValueError, match="ingress-host"):
        runner._run_driver("entry", [])


def test_direct_mode_points_openai_base_url_at_proxy(tmp_path, clean_env, monkeypatch):
    """record_literal + direct: proxy co-located + OPENAI_BASE_URL points at the proxy on
    the pod's routable host (no controller registration)."""
    _stub_proxy(monkeypatch)

    def _no_register(*a, **k):
        raise AssertionError("controller registration must NOT run in direct mode")

    monkeypatch.setattr(iu, "register_controller_endpoint", _no_register)
    monkeypatch.setenv("IRIS_ADVERTISE_HOST", "10.0.0.7")

    runner = _runner(tmp_path, record_literal=True, ingress_mode="direct")
    at_call = {}

    def _spy_skyrl(entrypoint, hydra_args):
        at_call["literal"] = os.environ.get(LITERAL_LOG_PATH_ENV)
        at_call["base"] = os.environ.get("OPENAI_BASE_URL")
        return 0

    monkeypatch.setattr(runner, "_run_skyrl", _spy_skyrl)
    assert runner._run_driver("entry", []) == 0
    assert at_call["literal"] is not None
    assert at_call["base"] == f"http://10.0.0.7:{lp.DEFAULT_LITERAL_PROXY_PORT}/v1"
