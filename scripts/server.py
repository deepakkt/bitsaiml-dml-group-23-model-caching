"""
Parameter server for the distributed model-caching experiment.
Handles GET_MODEL and POST_UPDATE requests over TCP and aggregates worker updates.
"""

import argparse
import socket
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from dmlc import config
from dmlc.dataset import load_meta
from dmlc.metrics import create_logger
from dmlc.model import build_model
from dmlc.net import (
    bytes_to_tensor_state,
    close_socket,
    compute_checksum,
    open_server_socket,
    recv_message,
    send_message,
    tensor_state_to_bytes,
)
from dmlc.utils import ensure_dir, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parameter server for distributed training")
    parser.add_argument("--host", type=str, default=config.DEFAULT_SERVER_HOST, help="Hostname to bind")
    parser.add_argument("--port", type=int, default=config.DEFAULT_SERVER_PORT, help="Port to bind")
    parser.add_argument("--mode", type=str, choices=["cache", "nocache"], default="nocache", help="Transfer mode")
    parser.add_argument("--data_dir", type=Path, default=Path("data"), help="Dataset directory (for meta only)")
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"), help="Root artifacts directory")
    parser.add_argument("--num_workers", type=int, default=config.DEFAULT_NUM_WORKERS, help="Expected worker count")
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED, help="Deterministic seed")
    parser.add_argument("--run_id", type=str, default="", help="Optional run identifier")
    return parser.parse_args()


def average_heads(states: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Simple arithmetic mean over a list of head state_dicts.
    """
    assert states, "No states to average"
    avg_state: Dict[str, torch.Tensor] = {}
    for key in states[0].keys():
        stacked = torch.stack([s[key] for s in states], dim=0)
        avg_state[key] = stacked.mean(dim=0)
    return avg_state


class ParameterServer:
    """
    Minimal parameter server that aggregates worker head updates per round.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        set_seed(args.seed)
        meta = load_meta(args.data_dir)
        self.model = build_model(meta, torch.device("cpu"))
        self.model_version = 0
        self.head_checksum = compute_checksum(self.model.head.state_dict())
        self.pending: Dict[int, List[Dict[str, torch.Tensor]]] = {}
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S")
        artifacts_dir = ensure_dir(Path(args.artifacts_dir) / f"distributed_{args.mode}")
        self.logger = create_logger(artifacts_dir, self.run_id, prefix=f"metrics_server_{args.mode}")

        self.socket = open_server_socket(args.host, args.port)
        self.socket.settimeout(1)

    def _log(self, payload: Dict) -> None:
        payload.setdefault("mode", self.args.mode)
        payload.setdefault("role", "server")
        payload.setdefault("worker_id", "server")
        payload.setdefault("run_id", self.run_id)
        self.logger.log(payload)

    def _full_model_payload(self) -> bytes:
        """
        Serialize embedding + head for cold starts or nocache mode.
        """
        state = {
            "embedding": self.model.embedding.state_dict(),
            "head": self.model.head.state_dict(),
        }
        return tensor_state_to_bytes(state)

    def _head_payload(self) -> bytes:
        """
        Serialize only the head parameters (the cached payload).
        """
        return tensor_state_to_bytes(self.model.head.state_dict())

    def _handle_get_model(self, header: Dict[str, Any], conn: socket.socket, bytes_recv: int) -> None:
        """
        Respond to a model fetch with either the full model or head-only patch.
        """
        round_idx = int(header.get("round", -1))
        worker_id = str(header.get("worker_id", "?"))

        with self.lock:
            want_full = bool(header.get("want_full", False))
            if self.args.mode == "nocache":
                payload = self._full_model_payload()
                payload_kind = "full"
            else:
                # cache mode: only the first call per worker needs the full model.
                if want_full:
                    payload = self._full_model_payload()
                    payload_kind = "full"
                else:
                    payload = self._head_payload()
                    payload_kind = "head"
            version = self.model_version
            checksum = self.head_checksum

        resp_header = {
            "status": "ok",
            "version": version,
            "payload_kind": payload_kind,
            "head_checksum": checksum,
        }
        bytes_sent = send_message(conn, resp_header, payload)
        self._log(
            {
                "run_id": header.get("run_id", self.run_id),
                "round": round_idx,
                "step": 0,
                "bytes_sent": bytes_sent,
                "bytes_recv": bytes_recv,
                "event": "send_model",
            }
        )

    def _aggregate_if_ready(self, round_idx: int) -> None:
        """
        Average head updates once all workers have contributed for this round.
        """
        updates = self.pending.get(round_idx, [])
        if len(updates) < self.args.num_workers:
            return

        avg_state = average_heads(updates)
        self.model.head.load_state_dict(avg_state)
        self.model_version = max(self.model_version, round_idx + 1)
        self.head_checksum = compute_checksum(self.model.head.state_dict())
        # Clear to free memory.
        self.pending.pop(round_idx, None)
        self._log(
            {
                "run_id": self.run_id,
                "round": round_idx,
                "step": 0,
                "bytes_sent": 0,
                "bytes_recv": 0,
                "event": "aggregate_round",
            }
        )

    def _handle_post_update(self, header: Dict[str, Any], payload: bytes, conn: socket.socket, bytes_recv: int) -> None:
        """
        Receive a worker head state, queue it, and acknowledge with the latest version.
        """
        worker_id = str(header.get("worker_id", "?"))
        round_idx = int(header.get("round", -1))
        head_state = bytes_to_tensor_state(payload)
        with self.lock:
            self.pending.setdefault(round_idx, []).append(head_state)
            self._aggregate_if_ready(round_idx)
            current_version = self.model_version
            checksum = self.head_checksum

        resp_header = {
            "status": "ok",
            "version": current_version,
            "head_checksum": checksum,
        }
        bytes_sent = send_message(conn, resp_header, b"")
        self._log(
            {
                "run_id": header.get("run_id", self.run_id),
                "round": round_idx,
                "step": 0,
                "bytes_sent": bytes_sent,
                "bytes_recv": bytes_recv,
                "event": "recv_update",
                "worker_id": worker_id,
            }
        )

    def _handle_client(self, conn: socket.socket, addr: Tuple[str, int]) -> None:
        """
        Handle messages from a single client in a loop until the connection closes.
        """
        try:
            while not self.stop_event.is_set():
                try:
                    header, payload, bytes_recv = recv_message(conn)
                except ConnectionError:
                    break
                msg_type = header.get("type")
                if msg_type == "get_model":
                    self._handle_get_model(header, conn, bytes_recv)
                elif msg_type == "post_update":
                    self._handle_post_update(header, payload, conn, bytes_recv)
                elif msg_type == "shutdown":
                    self.stop_event.set()
                    break
                else:
                    # Unknown message type; drop the connection to keep logic simple.
                    break
        finally:
            close_socket(conn)

    def serve(self) -> None:
        """
        Main accept loop: spawns a thread per connection.
        """
        print(f"[server] listening on {self.args.host}:{self.args.port} mode={self.args.mode}")
        threads: List[threading.Thread] = []
        try:
            while not self.stop_event.is_set():
                try:
                    conn, addr = self.socket.accept()
                except socket.timeout:
                    continue
                t = threading.Thread(target=self._handle_client, args=(conn, addr), daemon=True)
                t.start()
                threads.append(t)
        finally:
            close_socket(self.socket)
            for t in threads:
                t.join(timeout=1.0)
            self.logger.close()


def main() -> None:
    args = parse_args()
    server = ParameterServer(args)
    server.serve()


if __name__ == "__main__":
    main()
