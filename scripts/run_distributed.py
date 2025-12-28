"""
Orchestrator to run the distributed experiment in cache and nocache modes.
Spawns one server and three workers on localhost, waits for completion,
and prints a bandwidth summary.
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

from dmlc import config
from dmlc.net import connect, send_message
from dmlc.utils import ensure_dir

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run distributed model caching experiment")
    parser.add_argument("--mode", choices=["both", "cache", "nocache"], default="both", help="Which experiment(s) to run")
    parser.add_argument("--rounds", type=int, default=config.DEFAULT_ROUNDS, help="Training rounds per run")
    parser.add_argument("--local_steps", type=int, default=config.DEFAULT_LOCAL_STEPS, help="Steps per round per worker")
    parser.add_argument("--batch_size", type=int, default=config.DEFAULT_BATCH_SIZE, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=config.DEFAULT_LR, help="Learning rate for workers")
    parser.add_argument("--num_workers", type=int, default=config.DEFAULT_NUM_WORKERS, help="Number of worker processes")
    parser.add_argument("--host", type=str, default=config.DEFAULT_SERVER_HOST, help="Server host")
    parser.add_argument("--port", type=int, default=config.DEFAULT_SERVER_PORT, help="Server port")
    parser.add_argument("--data_dir", type=Path, default=Path("data"), help="Dataset directory")
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"), help="Root artifacts directory")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device string for workers")
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED, help="Base seed for reproducibility")
    parser.add_argument("--run_id", type=str, default="", help="Optional run identifier shared across processes")
    parser.add_argument("--overwrite_dataset", action="store_true", help="Force regenerate dataset before runs")
    return parser.parse_args()


def dataset_exists(data_dir: Path) -> bool:
    required = ["tokens.dat", "labels.dat", "meta.json"]
    return all((data_dir / name).exists() for name in required)


def maybe_generate_dataset(data_dir: Path, overwrite: bool) -> None:
    """
    Ensure the synthetic dataset exists by invoking the generator script if needed.
    """
    if dataset_exists(data_dir) and not overwrite:
        return
    script_path = REPO_ROOT / "tools" / "make_dataset.py"
    cmd = [sys.executable, str(script_path), "--out_dir", str(data_dir)]
    if overwrite:
        cmd.append("--overwrite")
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def start_server(mode: str, args: argparse.Namespace, run_id: str) -> subprocess.Popen:
    artifacts_dir = ensure_dir(args.artifacts_dir)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "server.py"),
        "--mode",
        mode,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--artifacts_dir",
        str(artifacts_dir),
        "--data_dir",
        str(args.data_dir),
        "--num_workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
        "--run_id",
        run_id,
    ]
    return subprocess.Popen(cmd, cwd=REPO_ROOT)


def start_workers(mode: str, args: argparse.Namespace, run_id: str) -> List[subprocess.Popen]:
    procs = []
    artifacts_dir = ensure_dir(args.artifacts_dir)
    for wid in range(args.num_workers):
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "worker.py"),
            "--mode",
            mode,
            "--worker_id",
            str(wid),
            "--rounds",
            str(args.rounds),
            "--local_steps",
            str(args.local_steps),
            "--batch_size",
            str(args.batch_size),
            "--lr",
            str(args.lr),
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--data_dir",
            str(args.data_dir),
            "--artifacts_dir",
            str(artifacts_dir),
            "--num_workers",
            str(args.num_workers),
            "--device",
            args.device,
            "--seed",
            str(args.seed),
            "--run_id",
            run_id,
        ]
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT)
        procs.append(proc)
    return procs


def shutdown_server(args: argparse.Namespace) -> None:
    """
    Ask the server to stop accepting new work.
    """
    try:
        sock = connect(args.host, args.port)
        send_message(sock, {"type": "shutdown"}, b"")
        sock.close()
    except Exception:
        # Best effort; the server process may already be gone.
        pass


def wait_for_processes(procs: List[subprocess.Popen], name: str) -> None:
    for p in procs:
        ret = p.wait()
        if ret != 0:
            raise RuntimeError(f"{name} process exited with code {ret}")


def load_bandwidth(artifacts_dir: Path, mode: str) -> int:
    """
    Sum bytes_recv from worker metric files as a proxy for server->worker traffic.
    """
    total = 0
    candidates = list(artifacts_dir.glob(f"metrics_worker*_{mode}_*.csv")) + list(artifacts_dir.glob(f"metrics_worker*_{mode}.csv"))
    for csv_path in candidates:
        try:
            with csv_path.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("event") in {"fetch_model", "send_update"}:
                        total += int(float(row.get("bytes_recv", 0)))
        except Exception:
            continue
    return total


def run_mode(mode: str, args: argparse.Namespace) -> None:
    run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S")
    print(f"[orchestrator] starting mode={mode} run_id={run_id}")
    server_proc = start_server(mode, args, run_id)
    time.sleep(1.0)  # give the server a moment to bind
    worker_procs = start_workers(mode, args, run_id)

    try:
        wait_for_processes(worker_procs, "worker")
    finally:
        shutdown_server(args)
        server_ret = server_proc.wait(timeout=10)
        if server_ret not in (0, None):
            raise RuntimeError(f"server exited with code {server_ret}")

    artifacts_dir = Path(args.artifacts_dir) / f"distributed_{mode}"
    total_bytes = load_bandwidth(artifacts_dir, mode)
    print(f"[orchestrator] mode={mode} total_server_to_workers_bytes={total_bytes}")


def main() -> None:
    args = parse_args()
    maybe_generate_dataset(args.data_dir, args.overwrite_dataset)

    modes = []
    if args.mode == "both":
        modes = ["nocache", "cache"]
    else:
        modes = [args.mode]

    for mode in modes:
        run_mode(mode, args)


if __name__ == "__main__":
    main()
