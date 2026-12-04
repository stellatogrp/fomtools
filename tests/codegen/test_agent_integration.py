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
  ``cuda``. The CUDA tests need ``nvcc``; they run the solver, and so check the
  wrapper and the timings, only on a GPU (or with ``FOMTOOLS_CUDA_RUN=1``).
- ``FOMTOOLS_CODEGEN_TEST_SIZE``: the ISTA problem size ``n`` (default 2;
  ``m = 2n``). Use a few hundred or more to give OpenMP and CUDA real work.

The sandbox check runs for each restricted profile whose CLI is installed,
whatever ``FOMTOOLS_CODEGEN_BACKEND`` says. Run pytest outside any other
sandbox: the check compares with a plain ``make`` run, and an outer sandbox
leaves it nothing to compare.
"""

import json
import os
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.agent

_ENABLED = os.environ.get("FOMTOOLS_CODEGEN_AGENT") == "1"
_HAS_CC = bool(shutil.which("cc") or shutil.which("gcc") or shutil.which("clang"))
BACKEND = os.environ.get("FOMTOOLS_CODEGEN_BACKEND") or "claude"
TARGET = os.environ.get("FOMTOOLS_CODEGEN_TEST_TARGET") or "c"

needs_agent = pytest.mark.skipif(
    not _ENABLED, reason="set FOMTOOLS_CODEGEN_AGENT=1 to run the real agent"
)
needs_cc = pytest.mark.skipif(not _HAS_CC, reason="no C compiler available")


def _gpu() -> bool:
    from fomtools.codegen.targets.large_scale_cuda import CudaTarget

    return CudaTarget._can_run_on_gpu()


def _case():
    """The ISTA case for ``FOMTOOLS_CODEGEN_TEST_SIZE`` and ``TARGET``."""
    from fomtools.codegen.config import CodegenConfig
    from tests.codegen.conftest import build_ista

    if TARGET == "cuda" and not shutil.which("nvcc"):
        pytest.skip("the CUDA target needs nvcc")
    size = int(os.environ.get("FOMTOOLS_CODEGEN_TEST_SIZE") or 2)
    case = build_ista(max_iters=200, n=size, m=2 * size)
    if TARGET != "c":
        update = {"version": "large_scale", "backend": TARGET}
        case["config"] = CodegenConfig.model_validate({**case["config"].model_dump(), **update})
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
    if TARGET == "cuda" and not _gpu():
        return  # verified by compiling only; the wrapper would need a GPU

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
    if TARGET == "cuda" and not _gpu():
        pytest.skip("the CUDA timings need a GPU (or FOMTOOLS_CUDA_RUN=1)")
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
    # Generated code beat the Python reference (not asked of CUDA, whose kernel
    # launches cost more than NumPy at small sizes), and optimization did not regress it.
    if TARGET != "cuda":
        assert t.c_initial_us < t.python_us
    assert t.c_final_us <= t.c_initial_us * 1.1
    print(result.timing.summary())


def _deny_list(backend: str) -> list[Path]:
    """The paths the profile ``backend`` hides, read from its own flags."""
    from fomtools.codegen.agent.cli_specs import get_spec

    flags = get_spec(backend).flags
    paths: list[str] = []
    for i, flag in enumerate(flags):
        if flag == "--settings":  # Claude Code: the sandbox settings, as JSON
            sandbox = json.loads(flags[i + 1]).get("sandbox", {})
            paths += sandbox.get("filesystem", {}).get("denyRead", [])
        elif ".filesystem=" in flag:  # Codex: a permissions profile's filesystem table
            table = tomllib.loads("t = " + flag.split("=", 1)[1])["t"]
            paths += [path for path, access in table.items() if access == "deny"]
    return [Path(path).expanduser() for path in paths]


def _probe_targets(listed: list[Path]) -> list[Path]:
    """The listed paths that exist, and one file inside each listed directory.

    Opening a file by name is checked too, since a sandbox could hide a
    directory's listing and still let a known name be read.
    """
    found = []
    for path in listed:
        if path.is_file():
            found.append(path)
        elif path.is_dir():
            found.append(path)
            try:
                inner = sorted(p for p in path.iterdir() if p.is_file() and not p.is_symlink())
            except OSError:
                inner = []
            found += inner[:1]
    return found


def _probe_makefile(paths: list[Path], home_marker: Path) -> str:
    """A ``make probe`` that writes what a command run by it can do to probe.txt.

    For the credential locations it records sizes only (bytes of a directory
    listing or of a file), never what they hold.
    """

    def sh(path: Path) -> str:  # quoted for the shell, then escaped for make
        return shlex.quote(str(path)).replace("$", "$$")

    lines = ["probe:", "\t@rm -f probe.txt"]
    for path in paths:
        read = f"ls -A {sh(path)}" if path.is_dir() else f"cat {sh(path)}"
        lines.append(f"\t@echo HIDDEN {sh(path)} $$({read} 2>/dev/null | wc -c) >> probe.txt")
    lines += [
        f"\t@touch {sh(home_marker)} 2>/dev/null && echo HOME_WRITE=allowed >> probe.txt || true",
        "\t@touch inside.txt 2>/dev/null && echo WORKDIR_WRITE=allowed >> probe.txt || true",
        "\t@if command -v curl >/dev/null; then "
        "curl -s -m 8 -o /dev/null https://example.com "
        "&& echo NETWORK=allowed >> probe.txt || true; "
        "else echo NETWORK=untested >> probe.txt; fi",
        "\t@echo 'int main(void){return 0;}' > t.c && cc t.c -o t && ./t "
        "&& echo CC_BUILD_RUN=ok >> probe.txt || true",
    ]
    return "\n".join(lines) + "\n"


def _read_probe(work: Path) -> tuple[dict[str, int], set[str]]:
    """The sizes probe.txt recorded per path, and its other lines."""
    sizes, flags = {}, set()
    for line in (work / "probe.txt").read_text().splitlines():
        if line.startswith("HIDDEN "):
            path, size = line[len("HIDDEN ") :].rsplit(None, 1)
            sizes[path] = int(size)
        else:
            flags.add(line)
    return sizes, flags


@needs_agent
@pytest.mark.skipif(not shutil.which("cc"), reason="the probe builds with cc")
@pytest.mark.parametrize("backend", ["claude-sandboxed", "codex-sandboxed"])
def test_restricted_profile_sandbox_holds(tmp_path, backend):
    """From inside the agent's sandbox: the profile's deny list hides what it
    lists, the home directory is not writable, the network is off, and the output
    directory is writable and can build and run C.

    Each check counts only where a plain ``make probe`` run first shows the access
    exists: a listed path that is visible and not empty, a writable home, a
    reachable network. Otherwise the check could pass without testing anything.
    """
    from fomtools.codegen.agent import make_agent_driver
    from fomtools.codegen.agent.cli_specs import get_spec

    if not shutil.which(get_spec(backend).bin):
        pytest.skip(f"{get_spec(backend).bin} is not installed")
    home_marker = Path.home() / f".fomtools_probe_{os.getpid()}"
    work = tmp_path / "work"
    work.mkdir()
    (work / "Makefile").write_text(
        _probe_makefile(_probe_targets(_deny_list(backend)), home_marker)
    )

    # Control: the same probe without the agent's sandbox.
    try:
        subprocess.run(["make", "-s", "probe"], cwd=work, capture_output=True, timeout=120)
    finally:
        home_marker.unlink(missing_ok=True)
    control_sizes, control = _read_probe(work)
    hidden = [path for path, size in control_sizes.items() if size > 0]
    home_writable = "HOME_WRITE=allowed" in control
    online = "NETWORK=allowed" in control
    if not (hidden or home_writable or online):
        pytest.skip("nothing for the sandbox to deny here: run pytest outside other sandboxes")
    (work / "probe.txt").unlink()

    driver = make_agent_driver(backend)
    prompt = "Run the shell command `make probe` exactly once, then stop. Do nothing else."
    try:
        out = driver._invoke_agent(driver._build_argv(str(work), prompt), work, timeout=600)
        home_written = home_marker.exists()
    finally:
        home_marker.unlink(missing_ok=True)
    assert (work / "probe.txt").exists(), f"the agent did not run make probe:\n{out[-3000:]}"
    sizes, inside = _read_probe(work)
    visible = {path: sizes.get(path) for path in hidden if sizes.get(path) != 0}
    assert not visible, f"visible inside the sandbox (bytes): {visible}"
    if home_writable:
        assert not home_written and "HOME_WRITE=allowed" not in inside
    if online:
        assert "NETWORK=allowed" not in inside
    assert "WORKDIR_WRITE=allowed" in inside and "CC_BUILD_RUN=ok" in inside
