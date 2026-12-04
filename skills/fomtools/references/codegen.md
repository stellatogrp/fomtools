# FOMTools Code Generation Reference

## Overview

FOMTools generates OSQP-style embedded C solvers from verified first-order
methods. An LLM coding agent translates each step into C and iterates against a
Python reference oracle until numerically verified.

Entry point: `generate_code(verifier, next_state, out_dir, config=...)`
or `Verifier.codegen(...)` / `Verifier.codegen_rolled(...)`.

## CodegenConfig

```python
from fomtools.codegen import CodegenConfig, TerminationSpec, TerminationKind

config = CodegenConfig(
    version="embedded",        # "embedded" or "large_scale"
    backend="c",               # "c", "openmp", or "cuda"
    solve_method=None,         # force "LDLT"/"LU"/"CG"; None = auto
    termination=TerminationSpec(
        kind=TerminationKind.INF_NORM_CHANGE,  # or MAX_ITERS, or OBJECTIVE (below)
        max_iters=1000,
        tol=1e-6,
        check_termination=1,   # check every N iters; 0 disables early exit
    ),                         # (default 1; 25 for OBJECTIVE)
    tol_verify=1e-6,           # float64 verification tolerance
    dtype="float64",           # "float64" or "float32" (tol_verify defaults to 1e-4)
    tol_kernel=None,           # per-kernel check vs reference; 1e-10 (float64) / 1e-4 (float32)
    num_verify_samples=8,      # random parameter instances for the verify data
    seed=0,                    # RNG seed for verify samples
    agent_model=None,          # --model for the agent CLI; None = FOMTOOLS_CODEGEN_MODEL or CLI default
    agent_timeout_s=600,       # translation-phase wall-clock budget, shared by all attempts
    agent_optimize_timeout_s=7200,  # budget for each code-optimization round
    agent_optimize_rounds=5,   # max optimization rounds
    agent_optimize_min_gain=0.02,   # a round gaining less than this ends the phase
    cg_auto_min_dim=256,       # AUTO upgrades SPD solves to CG at this dim (large-scale CUDA only)
)
```

## generate_code

```python
from fomtools.codegen import generate_code

# From a full recording (auto-rolls when stationary):
result = generate_code(verifier, None, "out/ista",
    config=config, iterates=z, name="ista",
    code_optimization=False, profile=False, roll=True,
    verbose=True)   # print progress (see below)

# From a single stationary iteration:
result = generate_code(verifier, next_state, "out/ista",
    config=config, name="ista")

# With scheduled (iteration-varying) coefficients:
result = generate_code(build_fn, None, "out/fista",
    schedules={"gamma": momentum_fn}, config=config)
```

### Progress output

`verbose=True` (also accepted by `Verifier.codegen`) prints one line per phase and
per code-optimization round (with a bar that shrinks with the solve time), then a
summary: translated vs. optimized time, the verification error, and the
optimizations the agent kept. A spinner with elapsed time shows on a terminal;
notebooks and logs get a line at the start of each phase. Colors are used only on
a terminal and never when `NO_COLOR` is set.

### Stopping on the verification objective

`TerminationKind.OBJECTIVE` stops at the first checked iteration `k` (every
`check_termination`-th, default 25, and always the last) with `r^k <= tol`, where
`r^k` is the objective set with `Verifier.maximize` in that norm (`ft.sum_squares`
is the squared two-norm). With `max_iters = K` and `r^K <= tol`
verified over the parameter set, the solver is guaranteed to stop by `K` with
`FOM_SOLVED`; `solution.residual` is `r^k` at the stop.

- The objective is written at iteration `K` over `w^K`, `w^{K-1}`. It is mapped
  exactly onto the loop's new state, current state and parameters; written on the
  extracted iteration (`next_state` frame) it may also read that iteration's step
  outputs. One-sided terms are ReLU steps recorded after the loop
  (`v.relu(A @ x_K - u)`), one ReLU per row and nothing else in that row.
- An objective written after the loop needs the tape: `codegen(iterates=...)`, or
  `codegen_rolled(..., iterates=...)`.
- Not representable (raises `ObjectiveExtractionError` with the fix): an iterate
  older than `w^{K-1}` (carry it in the state), a non-leaf accumulated iterate at
  `K` (use `iterate_trajectory`), a parameter the iteration never reads, nested or
  mixed ReLU rows, other nonlinear steps.
- Scheduled builds set the objective inside `build`; coefficients that follow the
  schedule are fitted like any other. An unrolled run evaluates it once at the end.
- Generated as `fom_objective(it, state, new_state[, params][, temps])` in its own
  non-editable `src/fom_objective.c` (`fom_ops.cu` on CUDA); `make verify` checks the stopping iteration, value and status, also
  at `check_termination` 1 and 7 and a capped `max_iter`.
- CLI: `--tol 1e-6 --objective [--check-termination N]`.

### Recording vs Rolled vs Scheduled

| Path | Input | Result |
|------|-------|--------|
| Recording | `verifier` + `iterates` (list of all z[k]) | Auto-rolls if possible; unrolled otherwise |
| Rolled | `verifier` + `next_state` (one iteration) | Always rolled; horizon from config |
| Scheduled | `build_fn` + `schedules` dict | Rolled with lookup table for varying coefficients |

## CodegenResult

```python
result.success      # bool: did the agent produce a verified solver?
result.ir           # FomIR: the intermediate representation
result.ir.unrolled  # bool: True if the body has >1 block
result.ir.body      # list of iteration blocks
result.timing       # TimingReport (if profile=True)
result.timing.summary()  # formatted timing string
```

## Accumulating Methods

Douglas-Rachford / ADMM carry state through expressions, not step outputs:

```python
z = vp.iterate_trajectory(K + 1)  # handles expression collapse automatically
z[0] = vp.iterate(n, lb=z0, ub=z0)
for k in range(1, K + 1):
    u = vp.implicit_linear(z[k-1] - q, output_mat=kkt)
    ut = vp.relu(2*u - z[k-1], proj_ranges=(n, dim))
    z[k] = z[k-1] + ut - u
```

`iterate_trajectory` with `collapse_expr="auto"` detects growing expression
support and collapses it. Without it, leaf support grows as 3, 5, 7, 9...
and generating the run takes quadratic matrix-vector products.

## Schedules (Iteration-Varying Coefficients)

For FISTA momentum, Nesterov coefficients, Halpern anchors:

```python
def momentum(k):
    """0-based loop index. k=0 is the first iteration."""
    beta = 1.0
    for _ in range(k + 1):
        beta_next = (1 + np.sqrt(1 + 4*beta**2)) / 2
        gamma, beta = (beta - 1) / beta_next, beta_next
    return gamma

def build(gamma):
    vp = ft.Verifier(method="simulator", obbt_solver=None)
    b_param = vp.parameter(m, lb=b-1, ub=b+1)
    y_prev = vp.iterate(n, lb=2, ub=2)
    y_curr = vp.iterate(n, lb=2, ub=2)
    extrap = y_curr + gamma * (y_curr - y_prev)
    y_next = vp.soft_threshold(At @ extrap + Bt @ b_param, lambd=t)
    return Recording(vp, next_state=[y_curr, y_next], state=[y_prev, y_curr])

generate_code(build, None, "out/fista", schedules={"gamma": momentum}, config=config)
```

The build function must produce expressions **affine** in the schedule scalar.
FOMTools probes at several values to recover M(gamma) = M0 + gamma * M1.
A non-affine dependency raises `ScheduleFitError`.

### What schedules cannot vary

- Factorized system matrices (e.g., ADMM rho that changes with k)
- Activation scalars (soft-threshold level, saturated-linear bounds)
- Constant offsets

## Linear Solves

Never form or store a matrix inverse. Codegen uses:

- **Sparse LDLt**: for SPD/quasidefinite systems (ADMM/OSQP KKT).
  Uses reverse Cuthill-McKee fill-reducing ordering.
- **LU**: for general non-symmetric systems.
- **CG**: indirect method for large/GPU problems (SPD only).

Generated code uses **division-free** triangular solves (diagonals stored as
reciprocals). Override with `CodegenConfig(solve_method="LDLT"/"LU"/"CG")`.

## Agent System

- `AgentDriver`: interface for the LLM coding agent.
- `StubAgentDriver`: drops a known-good golden solver for CI testing (no LLM needed).
- Real agents: Claude (default), Codex, Pi, Cursor, or custom CLI agents from `~/.config/fomtools/agents.yaml` (or `$FOMTOOLS_CODEGEN_AGENTS`).
- Without `driver=`, the default agent CLI runs (`claude`, or `FOMTOOLS_CODEGEN_BACKEND`); it must be installed and logged in. Set `FOMTOOLS_CODEGEN_AGENT=0` (or `false`, `no`, `off`) to disable real agents (a call without a driver then raises `RuntimeError`).
- Select backend: `FOMTOOLS_CODEGEN_BACKEND=claude`; select its model with `FOMTOOLS_CODEGEN_MODEL`
- `FOMTOOLS_CUDA_RUN=1|0` forces or disables GPU execution of the CUDA checks (default: detect with `nvidia-smi`). Without a GPU, `make verify` for the CUDA target only compiles.
- Check the machine first with `fomtools-codegen --doctor` (or `from fomtools.codegen import doctor; doctor()`): it reports the C compiler, `make`, OpenMP, `nvcc`/GPU/cuDSS and agent CLIs; it never calls a model.

### Time budgets and retries

Each phase has a wall-clock budget (`agent_timeout_s` for translation,
`agent_optimize_timeout_s` per optimization round) shared by all of its agent
attempts. The agent is told the deadline through `FOMTOOLS_DEADLINE`; the
default `claude` spec's hook refuses tool calls once it passes so the agent
writes its summary, and the process is ended at the budget. The verify/retry
loop (`run_verify_loop`, `max_attempts=5` on `CliAgentDriver`) re-prompts after a
failed check and starts no new attempt inside the final grace period. A missing
CLI or an authentication failure fails fast instead of being retried.

### Agent Phases

- **Translation phase**: translate IR to C -> verify against oracle (gate 1)
- **Code optimization phase** (optional, `code_optimization=True, profile=True`): profile -> optimize hottest region -> re-verify -> repeat until gains level off, in up to `agent_optimize_rounds` (5) rounds, each a fresh agent run on the best solver so far. Each round's rewrite is kept only if it passes the same check (gate 2) and is faster head to head; a round that fails, is slower, or gains less than `agent_optimize_min_gain` (2%) ends the phase, reverting to the best solver so far. `run_code_optimization` runs the phase on a copy of a translated solver.

## CLI Reference

```bash
fomtools-codegen --help

# Built-in examples:
fomtools-codegen --example ista      --out out/ista  --driver agent
fomtools-codegen --example dr        --out out/dr    --scaffold-only
fomtools-codegen --example mpc       --out out/mpc   --driver agent
fomtools-codegen --example cgqp      --out out/cgqp  --scaffold-only
fomtools-codegen --example pdhg_lp   --out out/pdhg  --scaffold-only
fomtools-codegen --example fista     --out out/fista  --scaffold-only
fomtools-codegen --example indef_kkt --out out/kkt    --scaffold-only
fomtools-codegen --example scheduled --out out/sched  --scaffold-only

# Custom FOM from a module:
fomtools-codegen --module mymodule.py --out out/custom --driver agent

# Options:
#   --scaffold-only    Emit everything except the solver body
#   --no-roll          Keep a recorded run unrolled
#   --version V        embedded (default) or large_scale
#   --backend B        c (default), openmp, or cuda
#   --solve-method M   auto (default), ldlt, lu, or cg (cg: large-scale, SPD only)
#   --max-iter N       Iteration horizon (default 1000)
#   --tol T            Stop on the inf-norm change (add --objective to stop on the
#                      verified objective; --check-termination N sets the period)
#   --dtype float32    Emit float32 instead of float64
#   --code-optimization / --no-code-optimization   Run / skip the optimization phase
#                      (default: on for --driver agent)
#   --no-profile       Skip timing
#   --translate-timeout S   Translation-phase budget in seconds (default 600)
#   --optimize-timeout S    Budget per optimization round (default 7200)
#   --optimize-rounds N     Max optimization rounds (default 5)
#   --optimize-min-gain F   Stop when a round gains less than F (default 0.02)
#   --driver stub      No model; pair with --golden <solver source>
#   --agent NAME       Select the agent backend
#   --doctor           Report compiler, make, OpenMP, CUDA and agent CLIs, then exit
#   --model NAME       Model for the agent CLI (default: FOMTOOLS_CODEGEN_MODEL)
```

### Custom module format

The module defines `build_fom()` returning a dict:

| Keys | Path |
|------|------|
| `verifier`, `iterates` | full recorded run, auto-rolled |
| `verifier`, `next_state` | rolled solver from one iteration |
| `build`, `schedules` | rolled with iteration-varying coefficients |

Optional keys: `name`, `state`, `params`.

## FomIR (Intermediate Representation)

```python
from fomtools.codegen import extract_ir, extract_unrolled_ir, extract_scheduled_ir

ir = extract_ir(verifier, next_state)
ir = extract_unrolled_ir(verifier, iterates)
ir = extract_scheduled_ir(build_fn, schedules, config)
```

`FomIR` contains: `body` (list of iteration blocks), `params`, `state_dim`,
`unrolled` flag, and metadata about factorizations and sparse matrices.

## ReferenceOracle

The NumPy ground truth for verification:

```python
from fomtools.codegen import ReferenceOracle

oracle = ReferenceOracle(ir)
result = oracle.run(param_values, initial_state, max_iters)
```

Generated code must match oracle output to `config.tol_verify`.
