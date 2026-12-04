"""Running the package's own checks (build, verify, bench, profile) with a time limit.

These commands build and run agent-written code, which may never return. Each
runs in its own session, so at the limit the whole process group is ended:
``make``, the compiler it started, and the solver binary.

The C compiler is also resolved here (`find_compiler`), since every process the
package starts must build with the same one (`build_env`).
"""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

#: Default limit, in seconds, of one check (`CodegenConfig.check_timeout_s`).
DEFAULT_CHECK_TIMEOUT_S = 1800

#: Exit status reported for a check that was ended at its limit (as ``timeout(1)``).
TIMEOUT_RETURNCODE = 124


#: Compilers tried, in this order, when ``$CC`` is unset and ``cc`` is not on PATH.
FALLBACK_COMPILERS = ("gcc", "clang")


def _cc_words(env: Mapping[str, str] | None = None) -> list[str]:
    """The words of ``$CC`` in ``env`` (``None``: this process's); none when unset or blank."""
    return (os.environ if env is None else env).get("CC", "").split()


def fallback_compiler(env: Mapping[str, str] | None = None) -> str | None:
    """The compiler used in place of a missing ``cc``, or ``None`` when none is needed.

    A bare ``make`` builds with ``$CC``, else ``cc`` (``CC ?= cc``). Only with
    ``$CC`` unset (or blank) in ``env`` and no ``cc`` on PATH is another compiler
    looked for: the first of `FALLBACK_COMPILERS` that is on PATH. A ``$CC`` that
    does not resolve gets no fallback, since it is what the user asked for.
    """
    if _cc_words(env) or shutil.which("cc"):
        return None
    return next((path for path in map(shutil.which, FALLBACK_COMPILERS) if path), None)


def find_compiler(env: Mapping[str, str] | None = None) -> str | None:
    """The C compiler the package builds with, or ``None``.

    ``$CC`` in ``env`` (``None``: this process's) when it is set and not blank,
    else ``cc``, else `fallback_compiler`. `build_env` makes ``make`` use the same.
    """
    words = _cc_words(env) or ["cc"]
    return shutil.which(words[0]) or fallback_compiler(env)


def blank_cc(env: Mapping[str, str] | None = None) -> bool:
    """Whether ``CC`` is set but empty or whitespace in ``env`` (``None``: this process's).

    ``make`` treats such a ``CC`` as set, so ``CC ?= cc`` keeps it and every
    build runs with an empty ``$(CC)``.
    """
    cc = (os.environ if env is None else env).get("CC")
    return cc is not None and not cc.split()


def build_env(env: dict[str, str] | None = None) -> dict[str, str] | None:
    """``env`` (``None``: this process's) with ``CC`` set to the compiler `find_compiler` returns.

    ``CC`` is set when ``env`` has a blank ``CC`` (see `blank_cc`) or when
    `fallback_compiler` is taken; a blank ``CC`` with no compiler at all is
    removed, so ``make`` uses its default. Otherwise ``env`` is returned
    unchanged, so that ``make`` reads ``$CC`` or its own default as usual.
    """
    base = os.environ if env is None else env
    if blank_cc(base):
        cc = find_compiler(base)
        rest = {key: value for key, value in base.items() if key != "CC"}
        return rest if cc is None else {**rest, "CC": cc}
    cc = fallback_compiler(base)
    if cc is None:
        return env
    return {**base, "CC": cc}


def decode_stream(stream) -> str:
    """Decode a captured subprocess stream that may be bytes, str, or absent.

    ``subprocess`` populates ``TimeoutExpired.stdout`` with whatever it
    captured before the timeout, but skips the text decoding it would have
    applied on the normal path — so the timeout branch sees ``bytes`` even under
    ``text=True``.
    """
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        return stream.decode("utf-8", errors="replace")
    return str(stream)


def popen_in_session(cmd: list[str], **kwargs) -> subprocess.Popen:
    """Start ``cmd`` in its own session, with text pipes for its output.

    The pipes decode UTF-8 and replace invalid bytes, so a check or agent that
    prints arbitrary bytes still gives a result instead of ``UnicodeDecodeError``.

    Its own session, so `kill_group` ends it together with what it started. The
    child inherits this thread's signal mask, and some imports block SIGINT and
    SIGTERM (``import cvxpygen`` does), so it is started with an empty mask and
    can still be interrupted and asked to stop. Its environment is `build_env`,
    so a ``make`` it runs, or that an agent it starts runs, builds with the
    compiler `find_compiler` returned.
    """
    kwargs["env"] = build_env(kwargs.get("env"))
    unmask = hasattr(signal, "pthread_sigmask")
    mask = signal.pthread_sigmask(signal.SIG_SETMASK, ()) if unmask else None
    try:
        return subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",  # invalid output must fail the check, not raise
            start_new_session=True,
            **kwargs,
        )
    finally:
        if unmask:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)


def kill_group(proc: subprocess.Popen, grace_s: float = 5.0) -> None:
    """End ``proc`` and every process in its session (it was started in its own).

    SIGTERM first so the process can stop what it started, then SIGKILL for whatever
    is still in the group after ``grace_s``. Also cleans up after a process that
    already exited, which leaves only its leftover children in the group.
    """
    if not hasattr(os, "killpg"):  # no process groups (Windows): end the process itself
        proc.kill()
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return  # the group is empty
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        try:
            proc.wait(timeout=0.05)  # reap the process so it does not hold the group
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, 0)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.05)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_check(
    cmd: list[str], cwd: str | Path, timeout_s: float | None = DEFAULT_CHECK_TIMEOUT_S, **kwargs
) -> subprocess.CompletedProcess:
    """Run ``cmd`` in ``cwd`` and capture its output, for at most ``timeout_s`` seconds.

    A command still running at the limit is ended together with everything it
    started. That is reported as a failure, not raised: the result has the
    nonzero ``returncode`` `TIMEOUT_RETURNCODE`, the output captured so far, and
    a note at the end of ``stderr`` saying the check was terminated. ``None``
    disables the limit. ``kwargs`` go to ``subprocess.Popen``.
    """
    proc = popen_in_session(cmd, cwd=str(cwd), **kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        kill_group(proc, grace_s=1.0)
        try:
            stdout, stderr = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired as late:  # a detached child still holds the pipes
            exc = late if late.stdout or late.stderr else exc
            stdout, stderr = decode_stream(exc.stdout), decode_stream(exc.stderr)
        note = (
            f"\n[fomtools: `{shlex.join(map(str, cmd))}` exceeded its {timeout_s:g}s limit and "
            "was terminated, probably because of a loop that does not terminate; any output "
            "above is partial.]\n"
        )
        return subprocess.CompletedProcess(cmd, TIMEOUT_RETURNCODE, stdout, stderr + note)
    except BaseException:  # e.g. KeyboardInterrupt: do not leave the check running
        kill_group(proc, grace_s=1.0)
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
