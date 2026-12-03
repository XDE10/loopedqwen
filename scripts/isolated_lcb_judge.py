"""Run the byte-identical author LCB judge in a disposable CPU-only sandbox.

The host never decodes private tests. One frozen code and one raw dataset row are
sent over stdin to a fresh network/PID/mount namespace. The author module owns
test decoding, dispatch, stdout normalization, and the unchanged 12 s deadline.
Returned diagnostics deliberately exclude subprocess stdout/stderr and test data.

Requires Linux ``unshare`` and ``bwrap``. There is no unsandboxed fallback.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
from typing import Any


AUTHOR_GRADER_SHA256 = "02da748bc53f36b89c99f0f407e255ecf6c64d3c99ce9abc59b28ab6f5282362"
AUTHOR_TIMEOUT_S = 12.0
SANDBOX_GRADER = "/sandbox/scripts/eval_public_coding.py"
SANDBOX_WORKER = "/sandbox/isolated_lcb_judge.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=8)
def _runtime_info(runtime_python: str) -> dict[str, str]:
    program = (
        "import json,sys;print(json.dumps({'executable':sys.executable,"
        "'prefix':sys.prefix,'base_prefix':sys.base_prefix,"
        "'python_version':sys.version.split()[0]}))"
    )
    proc = subprocess.run(
        [runtime_python, "-I", "-c", program], capture_output=True,
        text=True, timeout=15, check=True,
    )
    return json.loads(proc.stdout)


def _namespace(name: str) -> str:
    return os.readlink(f"/proc/self/ns/{name}")


def _sandbox_command(runtime_python: str, grader_source: Path) -> list[str]:
    info = _runtime_info(runtime_python)
    # Outer unshare avoids bwrap's NETLINK_ROUTE setup, which some managed
    # execution hosts prohibit even though network namespace creation works.
    cmd = [
        "unshare", "--user", "--map-root-user", "--net",
        "bwrap", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
        "--cap-drop", "ALL", "--die-with-parent", "--new-session",
        "--clearenv", "--setenv", "LANG", "C.UTF-8",
        "--setenv", "PATH", "/usr/bin:/bin",
    ]
    mounts = [Path("/usr"), Path("/lib"), Path("/lib64")]
    for value in [info["base_prefix"], info["prefix"]]:
        path = Path(value)
        if path not in mounts and not any(path.is_relative_to(p) for p in mounts):
            mounts.append(path)
    for path in mounts:
        if path.exists():
            cmd.extend(["--ro-bind", str(path), str(path)])
    cmd.extend([
        "--ro-bind", str(Path(__file__).resolve()), SANDBOX_WORKER,
        "--ro-bind", str(grader_source), SANDBOX_GRADER,
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--chdir", "/tmp", "--", runtime_python, "-I", SANDBOX_WORKER,
        "--sandbox-worker",
    ])
    return cmd


def grade_one(
    row: dict[str, Any],
    code: str | None,
    runtime_python: str | Path,
    grader_source: str | Path,
    outer_timeout: float = 45.0,
) -> dict[str, Any]:
    """Judge one preselected submission without leaking private diagnostics.

    ``passed`` is bool only for ``execution_status == 'judged'``. Infrastructure
    errors carry ``passed=None`` and must never be counted as wrong answers.
    ``elapsed_s`` includes sandbox startup; ``judge_elapsed_s`` covers only the
    unchanged author function. ``cpu_s`` sums worker and its reaped children.
    A caller may reuse a result for identical (row, code, runtime, grader) hashes.
    """
    started = time.perf_counter()
    result: dict[str, Any] = {
        "passed": None, "execution_status": "infra_error", "elapsed_s": 0.0,
        "cpu_s": None, "python_version": None, "grader_hash": None,
        "isolation": {"backend": "unshare+bwrap", "gpu_used": False},
    }
    proc = None
    try:
        if outer_timeout <= AUTHOR_TIMEOUT_S:
            raise ValueError("outer_timeout must exceed author deadline")
        runtime = os.path.abspath(os.fspath(runtime_python))  # Preserve venv symlink.
        grader = Path(grader_source).resolve(strict=True)
        result["grader_hash"] = _sha256(grader)
        if result["grader_hash"] != AUTHOR_GRADER_SHA256:
            result["error_type"] = "GraderHashMismatch"
            return result
        runtime_info = _runtime_info(runtime)
        result["python_version"] = runtime_info["python_version"]
        if result["python_version"] != "3.12.3":
            result["error_type"] = "PythonVersionMismatch"
            return result
        payload = {
            "row": row, "code": code, "grader_hash": result["grader_hash"],
            "host_net_namespace": _namespace("net"),
            "host_pid_namespace": _namespace("pid"),
            "host_repo_path": str(Path(__file__).resolve().parents[1]),
        }
        proc = subprocess.Popen(
            _sandbox_command(runtime, grader), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(json.dumps(payload), timeout=outer_timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            result["error_type"] = "OuterSandboxTimeout"
            return result
        result["sandbox_returncode"] = proc.returncode
        if proc.returncode != 0:
            # No stderr text: it could contain private test data.
            result["error_type"] = "SandboxProcessFailed"
            result["stderr_bytes"] = len(stderr.encode("utf-8"))
            return result
        try:
            reported = json.loads(stdout)
        except (ValueError, TypeError):
            result["error_type"] = "SandboxProtocolError"
            return result
        if reported.get("protocol") != "isolated-lcb-judge-v1":
            result["error_type"] = "SandboxProtocolError"
            return result
        allowed = {
            "passed", "execution_status", "cpu_s", "python_version",
            "grader_hash", "isolation", "judge_elapsed_s", "error_type",
        }
        result.update({key: reported[key] for key in allowed if key in reported})
        if result["execution_status"] == "judged" and not isinstance(result["passed"], bool):
            result.update(passed=None, execution_status="infra_error", error_type="InvalidVerdict")
        return result
    except Exception as exc:
        result["error_type"] = type(exc).__name__
        return result
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
        result["elapsed_s"] = time.perf_counter() - started


def _isolation_telemetry(payload: dict[str, Any]) -> dict[str, Any]:
    status = Path("/proc/self/status").read_text()
    capabilities = next(line.split()[1] for line in status.splitlines() if line.startswith("CapEff:"))
    net_namespace = _namespace("net")
    pid_namespace = _namespace("pid")
    return {
        "backend": "unshare+bwrap", "gpu_used": False,
        "network_namespace_changed": net_namespace != payload["host_net_namespace"],
        "pid_namespace_changed": pid_namespace != payload["host_pid_namespace"],
        "effective_capabilities": capabilities,
        "host_repo_visible": Path(payload["host_repo_path"]).exists(),
        "host_home_visible": Path("/home").exists(),
        "grader_mount_readonly": bool(os.statvfs(SANDBOX_GRADER).f_flag & os.ST_RDONLY),
        "environment_keys": sorted(os.environ),
    }


def _sandbox_worker() -> int:
    output: dict[str, Any] = {
        "protocol": "isolated-lcb-judge-v1", "passed": None,
        "execution_status": "infra_error", "python_version": sys.version.split()[0],
        "grader_hash": None,
    }
    try:
        payload = json.load(sys.stdin)
        output["isolation"] = _isolation_telemetry(payload)
        isolation = output["isolation"]
        if not (
            isolation["network_namespace_changed"] and isolation["pid_namespace_changed"]
            and isolation["effective_capabilities"] == "0000000000000000"
            and not isolation["host_repo_visible"] and not isolation["host_home_visible"]
            and isolation["grader_mount_readonly"]
        ):
            raise RuntimeError("isolation probe failed")
        output["grader_hash"] = _sha256(Path(SANDBOX_GRADER))
        if output["grader_hash"] != AUTHOR_GRADER_SHA256 or output["grader_hash"] != payload["grader_hash"]:
            raise ValueError("grader hash mismatch")
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        spec = importlib.util.spec_from_file_location("author_lcb_grader", SANDBOX_GRADER)
        assert spec is not None and spec.loader is not None
        grader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(grader)
        started = time.perf_counter()
        passed = grader.grade_livecodebench(payload["row"], payload["code"], timeout_s=AUTHOR_TIMEOUT_S)
        output.update(
            passed=bool(passed), execution_status="judged",
            judge_elapsed_s=time.perf_counter() - started,
        )
    except BaseException as exc:
        output["error_type"] = type(exc).__name__
    finally:
        own = resource.getrusage(resource.RUSAGE_SELF)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        output["cpu_s"] = own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime
        print(json.dumps(output, sort_keys=True), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sandbox-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.sandbox_worker:
        return _sandbox_worker()
    parser.error("Import grade_one(); this entry point is the internal sandbox worker.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
