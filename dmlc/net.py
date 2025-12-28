"""
Networking helpers for the distributed experiment: length-prefixed messages,
byte counting, and tensor (de)serialization utilities shared by server/workers.
"""

import hashlib
import io
import json
import socket
import struct
from typing import Any, Dict, Tuple

import torch

# Two unsigned 64-bit lengths: header bytes, payload bytes.
_LEN_STRUCT = struct.Struct("!QQ")
DEFAULT_TIMEOUT = 10


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """
    Receive exactly n bytes or raise if the connection closes early.
    """
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed during receive")
        buf.extend(chunk)
    return bytes(buf)


def send_message(sock: socket.socket, header: Dict[str, Any], payload: bytes = b"") -> int:
    """
    Send a single message with a JSON header and optional binary payload.
    Returns total bytes sent (prefix + header + payload).
    """
    header_bytes = json.dumps(header).encode("utf-8")
    prefix = _LEN_STRUCT.pack(len(header_bytes), len(payload))
    sock.sendall(prefix)
    sock.sendall(header_bytes)
    if payload:
        sock.sendall(payload)
    return _LEN_STRUCT.size + len(header_bytes) + len(payload)


def recv_message(sock: socket.socket) -> Tuple[Dict[str, Any], bytes, int]:
    """
    Receive one message. Returns (header_dict, payload_bytes, total_bytes_received).
    """
    prefix = _recv_exact(sock, _LEN_STRUCT.size)
    header_len, payload_len = _LEN_STRUCT.unpack(prefix)
    header_bytes = _recv_exact(sock, header_len)
    payload = _recv_exact(sock, payload_len) if payload_len else b""
    header = json.loads(header_bytes.decode("utf-8"))
    total = _LEN_STRUCT.size + header_len + payload_len
    return header, payload, total


def tensor_state_to_bytes(state: Dict[str, Any]) -> bytes:
    """
    Serialize a state_dict-like mapping to bytes via torch.save for correctness.
    """
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


def bytes_to_tensor_state(payload: bytes) -> Dict[str, Any]:
    """
    Inverse of tensor_state_to_bytes; always map tensors to CPU for aggregation.
    """
    buf = io.BytesIO(payload)
    return torch.load(buf, map_location="cpu")


def compute_checksum(state: Dict[str, Any]) -> str:
    """
    Compute a SHA256 checksum of the serialized tensor state for integrity checks.
    """
    payload = tensor_state_to_bytes(state)
    return hashlib.sha256(payload).hexdigest()


def tensor_num_bytes(state: Dict[str, Any]) -> int:
    """
    Rough size estimation of a tensor state_dict in bytes for logging.
    """
    total = 0
    for tensor in state.values():
        if torch.is_tensor(tensor):
            total += tensor.numel() * tensor.element_size()
    return total


def open_server_socket(host: str, port: int) -> socket.socket:
    """
    Bind and listen on the given host/port. Caller is responsible for closing.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen()
    return sock


def connect(host: str, port: int, timeout: int = DEFAULT_TIMEOUT) -> socket.socket:
    """
    Open a client socket to the server with a small timeout to fail fast.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    sock.connect((host, port))
    sock.settimeout(None)
    return sock


def close_socket(sock: socket.socket) -> None:
    """
    Close a socket quietly.
    """
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except Exception:
        pass
    try:
        sock.close()
    except Exception:
        pass
