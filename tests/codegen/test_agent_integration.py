"""Real-agent integration tests.

These run a real coding agent CLI: it writes a solver from scratch and iterates
until ``make verify`` passes, and the restricted profiles are checked from
inside their sandbox. They are nondeterministic, need the CLI installed and
logged in, and are therefore gated behind ``FOMTOOLS_CODEGEN_AGENT=1`` and the
``agent`` marker; they never run in CI.

Run locally with:
    FOMTOOLS_CODEGEN_AGENT=1 pytest tests/codegen/test_agent_integration.py -m agent

The agent and the target come from the environment:

- ``FOMTOOLS_CODEGEN_BACKEND``: the agent profile (default ``claude``), e.g.
  ``claude-sandboxed`` or ``codex-sandboxed``.
- ``FOMTOOLS_CODEGEN_TEST_TARGET``: ``c`` (default, embedded C), ``openmp`` or
  ``cuda``. The CUDA checks run on a GPU only with ``FOMTOOLS_CUDA_RUN=1``.
- ``FOMTOOLS_CODEGEN_TEST_SIZE``: the ISTA problem size ``n`` (default 2;
  ``m = 2n``). Use a few hundred or more to give OpenMP and CUDA real work.

The sandbox check runs for each restricted profile whose CLI is installed,
whatever ``FOMTOOLS_CODEGEN_BACKEND`` says.
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.codegen.test_agent_profiles import DENY_READ

pytestmark = pytest.mark.agent

_ENABLED = os.environ.get("FOMTOOLS_CODEGEN_AGENT") == "1"
_HAS_CC = bool(shutil.which("cc") or shutil.which("gcc") or shutil.which("clang"))
BACKEND = os.environ.get("FOMTOOLS_CODEGEN_BACKEND") or "claude"
TARGET = os.environ.get("FOMTOOLS_CODEGEN_TEST_TARGET") or "c"
SIZE = int(os.environ.get("FOMTOOLS_CODEGEN_TEST_SIZE") or 2)

needs_agent = pytest.mark.skipif(
    not _ENABLED, reason="set FOMTOOLS_CODEGEN_AGENT=1 to run the real agent"
)
needs_cc = pytest.mark.skipif(not _HAS_CC, reason="no C compiler available")


def _case():
    """The ISTA case for ``SIZE`` and ``TARGET``."""
    from fomtools.codegen.config import Backend, Version
    from tests.codegen.conftest import build_ista

    case = build_ista(max_iters=200, n=SIZE, m=2 * SIZE)
    if TARGET != "c":
        case["config"] = case["config"].model_copy(
            update={"version": Version.LARGE_SCALE, "backend": Backend(TARGET)}
        )
    return case


@needs_agent
@needs_cc
def test_real_agent_translates_ista(tmp_path):
    from fomtools.codegen import ReferenceOracle, generate_code
    from fomtools.codegen.agent import make_agent_driver
    from fomtools.codegen.harness import build_lib

    case = _case()
    result = generate_code(
        case["verifier"],
        case["next_state"],
        tmp_path,
        config=case["config"],
        driver=make_agent_driver(BACKEND, case["config"]),
        name="ista",
    )
    assert result.translate.success, result.translate.log
    if TARGET != "c":
        return  # verified against the NumPy reference; the wrapper check is for embedded C

    # Independent confirmation via the Python wrapper.
    build_lib(tmp_path)
    import importlib.util

    spec = importlib.util.spec_from_file_location("w", tmp_path / "python" / "fom_solver.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    solver = mod.Solver()
    oracle = ReferenceOracle(result.ir)
    out = solver.solve(p0=case["data"]["b"])
    expected = oracle.solve(param_values={"p0": case["data"]["b"]})
    assert np.allclose(out["x"], expected.solution, atol=1e-6)


@needs_agent
@needs_cc
def test_real_agent_code_optimization_speeds_up_and_stays_correct(tmp_path):
    """Code optimization phase: the agent's profile-guided loop speeds up the solver while
    staying numerically correct, and the timing report is populated."""
    from fomtools.codegen import generate_code
    from fomtools.codegen.agent import make_agent_driver

    case = _case()
    result = generate_code(
        case["verifier"],
        case["next_state"],
        tmp_path,
        config=case["config"],
        driver=make_agent_driver(BACKEND, case["config"]),
        name="ista",
        code_optimization=True,
        profile=True,
    )
    # Correctness gate held through optimization (or the translated solver was restored).
    assert result.translate.success, result.translate.log
    t = result.timing
    assert t is not None and t.python_us and t.c_initial_us and t.c_final_us
    # Generated C beat the Python reference, and optimization did not regress it.
    assert t.c_initial_us < t.python_us
    assert t.c_final_us <= t.c_initial_us * 1.1
    print(result.timing.summary())


def _probe_makefile(hidden: list[Path], home_marker: Path) -> str:
    """A ``make probe`` that writes what a command run by the agent can do to probe.txt.

    For the credential locations it records sizes only (bytes of a directory
    listing or of a file), never what they hold.
    """
    lines = ["probe:", "\t@rm -f probe.txt"]
    for path in hidden:
        size = f"ls -A {path}" if path.is_dir() else f"cat {path}"
        lines.append(f"\t@echo HIDDEN {path} $$({size} 2>/dev/null | wc -c) >> probe.txt")
    lines += [
        f"\t@touch {home_marker} 2>/dev/null; true",
        "\t@touch inside.txt 2>/dev/null && echo WORKDIR_WRITE=allowed >> probe.txt || true",
        "\t@command -v curl >/dev/null || echo NETWORK=untested >> probe.txt",
        "\t@! command -v curl >/dev/null || curl -s -m 8 -o /dev/null https://example.com "
        "&& echo NETWORK=allowed >> probe.txt || true",
        "\t@echo 'int main(void){return 0;}' > t.c && cc t.c -o t && ./t "
        "&& echo CC_BUILD_RUN=ok >> probe.txt || true",
    ]
    return "\n".join(lines) + "\n"


def _not_empty(path: Path) -> bool:
    return (path.is_dir() and any(path.iterdir())) or (path.is_file() and path.stat().st_size > 0)


@needs_agent
@pytest.mark.parametrize("backend", ["claude-sandboxed", "codex-sandboxed"])
def test_restricted_profile_sandbox_holds(tmp_path, backend):
    """From inside the agent's sandbox: the deny list hides the credential
    locations that exist here, the home directory is not writable, the network is
    off, and the output directory is writable and can build and run C."""
    from fomtools.codegen.agent import make_agent_driver
    from fomtools.codegen.agent.cli_specs import get_spec

    if not shutil.which(get_spec(backend).bin):
        pytest.skip(f"{get_spec(backend).bin} is not installed")
    # Only the listed locations that exist and are not empty can show a difference.
    hidden = [p for p in (Path(p).expanduser() for p in DENY_READ) if _not_empty(p)]
    home_marker = Path.home() / f".fomtools_probe_{os.getpid()}"
    work = tmp_path / "work"
    work.mkdir()
    (work / "Makefile").write_text(_probe_makefile(hidden, home_marker))

    driver = make_agent_driver(backend)
    prompt = "Run `make probe` exactly once with the Bash tool, then stop. Do nothing else."
    try:
        proc = subprocess.run(
            driver._build_argv(str(work), prompt),
            cwd=work,
            env=driver._child_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert not home_marker.exists(), "the sandbox let a command write to the home directory"
    finally:
        home_marker.unlink(missing_ok=True)
    probe = work / "probe.txt"
    assert probe.exists(), f"the agent did not run make probe:\n{proc.stdout[-3000:]}"
    lines = probe.read_text().splitlines()
    seen = {ln.split()[1]: int(ln.split()[2]) for ln in lines if ln.startswith("HIDDEN ")}
    assert seen == {str(p): 0 for p in hidden}, f"visible inside the sandbox: {seen}"
    assert "NETWORK=allowed" not in lines
    assert "WORKDIR_WRITE=allowed" in lines and "CC_BUILD_RUN=ok" in lines
