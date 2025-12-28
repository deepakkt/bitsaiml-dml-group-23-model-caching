"""
Worker process for the distributed model-caching experiment.
Fetches parameters, trains locally, and pushes head updates back to the server.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from dmlc import config
from dmlc.dataset import MemmapDataset, load_meta, load_splits
from dmlc.metrics import create_logger
from dmlc.model import build_model
from dmlc.net import (
    bytes_to_tensor_state,
    compute_checksum,
    connect,
    recv_message,
    send_message,
    tensor_state_to_bytes,
)
from dmlc.utils import ensure_dir, set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Worker for distributed training")
    parser.add_argument("--host", type=str, default=config.DEFAULT_SERVER_HOST, help="Server host")
    parser.add_argument("--port", type=int, default=config.DEFAULT_SERVER_PORT, help="Server port")
    parser.add_argument("--worker_id", type=int, required=True, help="Worker identifier (0-based)")
    parser.add_argument("--mode", type=str, choices=["cache", "nocache"], default="nocache", help="Transfer mode")
    parser.add_argument("--rounds", type=int, default=config.DEFAULT_ROUNDS, help="Number of training rounds")
    parser.add_argument("--local_steps", type=int, default=config.DEFAULT_LOCAL_STEPS, help="Steps per round")
    parser.add_argument("--batch_size", type=int, default=config.DEFAULT_BATCH_SIZE, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=config.DEFAULT_LR, help="Learning rate for local SGD")
    parser.add_argument("--data_dir", type=Path, default=Path("data"), help="Dataset directory")
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"), help="Root artifacts directory")
    parser.add_argument("--num_workers", type=int, default=config.DEFAULT_NUM_WORKERS, help="Total workers for sharding")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device string")
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED, help="Base seed")
    parser.add_argument("--run_id", type=str, default="", help="Run identifier from orchestrator")
    parser.add_argument("--overwrite_dataset", action="store_true", help="Force regenerate dataset if present")
    return parser.parse_args()


def dataset_exists(data_dir: Path) -> bool:
    return all((data_dir / name).exists() for name in [config.TOKENS_FILENAME, config.LABELS_FILENAME, config.META_FILENAME])


def maybe_generate_dataset(data_dir: Path, overwrite: bool) -> None:
    if dataset_exists(data_dir) and not overwrite:
        return
    script_path = REPO_ROOT / "tools" / "make_dataset.py"
    cmd = [sys.executable, str(script_path), "--out_dir", str(data_dir)]
    if overwrite:
        cmd.append("--overwrite")
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def shard_bounds(data_dir: Path, worker_id: int, num_workers: int) -> Tuple[int, int]:
    """
    Deterministically slice the training split into contiguous shards per worker.
    """
    splits = load_splits(data_dir, load_meta(data_dir)["num_samples"])
    train_start, train_end = splits["train"]
    total_train = train_end - train_start
    base = total_train // num_workers
    remainder = total_train % num_workers
    offset = worker_id * base + min(worker_id, remainder)
    length = base + (1 if worker_id < remainder else 0)
    start = train_start + offset
    end = start + length
    return start, end


def build_loader(data_dir: Path, worker_id: int, num_workers: int, batch_size: int, seed: int) -> DataLoader:
    start, end = shard_bounds(data_dir, worker_id, num_workers)
    generator = torch.Generator()
    generator.manual_seed(seed + worker_id)
    ds = MemmapDataset(data_dir, split="train", start_override=start, end_override=end)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0)


def infinite_iterator(loader: DataLoader):
    """
    Re-yield batches forever without caching the entire dataset in memory.
    """
    while True:
        for batch in loader:
            yield batch


def fetch_model(
    args: argparse.Namespace,
    model: torch.nn.Module,
    cached_version: int,
    want_full: bool,
    run_id: str,
    round_idx: int,
) -> Tuple[int, bool, int, int]:
    """
    Request the latest model. Returns (new_version, checksum_ok, bytes_sent, bytes_recv).
    """
    sock = connect(args.host, args.port)
    req_header = {
        "type": "get_model",
        "mode": args.mode,
        "from_version": cached_version,
        "want_full": want_full,
        "worker_id": args.worker_id,
        "run_id": run_id,
        "round": round_idx,
    }
    bytes_sent = send_message(sock, req_header, b"")
    resp_header, payload, bytes_recv = recv_message(sock)
    sock.close()

    payload_kind = resp_header.get("payload_kind")
    if payload_kind == "full":
        state = bytes_to_tensor_state(payload)
        model.embedding.load_state_dict(state["embedding"])
        model.head.load_state_dict(state["head"])
    elif payload_kind == "head":
        head_state = bytes_to_tensor_state(payload)
        model.head.load_state_dict(head_state)
    else:
        raise RuntimeError(f"Unknown payload_kind: {payload_kind}")

    checksum = resp_header.get("head_checksum", "")
    checksum_ok = checksum == compute_checksum(model.head.state_dict())
    new_version = int(resp_header.get("version", cached_version))
    return new_version, checksum_ok, bytes_sent, bytes_recv


def send_update(
    args: argparse.Namespace,
    model: torch.nn.Module,
    round_idx: int,
    cached_version: int,
    run_id: str,
) -> Tuple[int, int, int]:
    """
    Push the current head to the server. Returns (server_version, bytes_sent, bytes_recv).
    """
    payload = tensor_state_to_bytes(model.head.state_dict())
    sock = connect(args.host, args.port)
    header = {
        "type": "post_update",
        "worker_id": args.worker_id,
        "round": round_idx,
        "from_version": cached_version,
        "run_id": run_id,
    }
    bytes_sent = send_message(sock, header, payload)
    resp_header, _, bytes_recv = recv_message(sock)
    sock.close()
    server_version = int(resp_header.get("version", cached_version))
    return server_version, bytes_sent, bytes_recv


def train_one_round(
    model: torch.nn.Module,
    data_iter,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    local_steps: int,
    device: torch.device,
    logger,
    run_id: str,
    round_idx: int,
    worker_id: int,
    start_step: int,
    mode: str,
) -> int:
    """
    Run a fixed number of local training steps and emit loss metrics.
    """
    global_step = start_step
    model.train()
    for _ in range(local_steps):
        tokens, labels = next(data_iter)
        tokens = tokens.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(tokens)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        global_step += 1

        logger.log(
            {
                "run_id": run_id,
                "mode": mode,
                "role": "worker",
                "worker_id": str(worker_id),
                "round": round_idx,
                "step": global_step,
                "loss": float(loss.item()),
                "bytes_sent": 0,
                "bytes_recv": 0,
                "event": "train_step",
            }
        )
    return global_step


def main() -> None:
    args = parse_args()
    if args.worker_id < 0 or args.worker_id >= args.num_workers:
        raise SystemExit("worker_id must be within [0, num_workers)")

    set_seed(args.seed + args.worker_id)
    maybe_generate_dataset(args.data_dir, args.overwrite_dataset)
    meta = load_meta(args.data_dir)

    device = torch.device(args.device)
    model = build_model(meta, device)
    model.embedding.weight.requires_grad_(False)
    optimizer = torch.optim.SGD([p for p in model.head.parameters() if p.requires_grad], lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    train_loader = build_loader(args.data_dir, args.worker_id, args.num_workers, args.batch_size, args.seed)
    data_iter = infinite_iterator(train_loader)

    run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S")
    artifacts_dir = ensure_dir(Path(args.artifacts_dir) / f"distributed_{args.mode}")
    logger = create_logger(artifacts_dir, run_id, prefix=f"metrics_worker{args.worker_id}_{args.mode}")

    cached_version = -1
    want_full = True  # cache mode cold-start fetch
    global_step = 0

    for round_idx in range(args.rounds):
        # Wait for the expected global version to be available.
        target_version = round_idx
        while True:
            new_version, checksum_ok, bytes_sent_req, bytes_recv_resp = fetch_model(
                args, model, cached_version, want_full or args.mode == "nocache", run_id, round_idx
            )
            logger.log(
                {
                    "run_id": run_id,
                    "mode": args.mode,
                    "role": "worker",
                    "worker_id": str(args.worker_id),
                    "round": round_idx,
                    "step": global_step,
                    "bytes_sent": bytes_sent_req,
                    "bytes_recv": bytes_recv_resp,
                    "checksum_ok": checksum_ok,
                    "event": "fetch_model",
                }
            )
            cached_version = new_version
            want_full = False  # only the very first fetch needs the embedding in cache mode
            if cached_version >= target_version:
                break
            time.sleep(0.2)

        # Local training for this round.
        global_step = train_one_round(
            model,
            data_iter,
            criterion,
            optimizer,
            args.local_steps,
            device,
            logger,
            run_id,
            round_idx,
            args.worker_id,
            global_step,
            args.mode,
        )

        server_version, bytes_sent_update, bytes_recv_update = send_update(args, model, round_idx, cached_version, run_id)
        logger.log(
            {
                "run_id": run_id,
                "mode": args.mode,
                "role": "worker",
                "worker_id": str(args.worker_id),
                "round": round_idx,
                "step": global_step,
                "bytes_sent": bytes_sent_update,
                "bytes_recv": bytes_recv_update,
                "event": "send_update",
            }
        )
        cached_version = server_version
        logger.log(
            {
                "run_id": run_id,
                "mode": args.mode,
                "role": "worker",
                "worker_id": str(args.worker_id),
                "round": round_idx,
                "step": global_step,
                "bytes_sent": 0,
                "bytes_recv": 0,
                "event": "round_complete",
            }
        )

    logger.close()
    print(f"[worker {args.worker_id}] completed rounds={args.rounds} mode={args.mode}")


if __name__ == "__main__":
    main()
