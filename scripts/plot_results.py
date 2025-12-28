#!/usr/bin/env python
"""
Plotting utility for the model-caching experiment.
Reads metrics from artifacts, summarizes bandwidth, and renders comparison plots.
"""

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Point Matplotlib and fontconfig at writable cache directories to avoid noisy warnings on constrained setups.
MPLCONFIG_PATH = Path(os.environ.setdefault("MPLCONFIGDIR", str(Path("artifacts/plots/mplconfig"))))
XDG_CACHE_PATH = Path(os.environ.setdefault("XDG_CACHE_HOME", str(Path("artifacts/plots/cache"))))
MPLCONFIG_PATH.mkdir(parents=True, exist_ok=True)
XDG_CACHE_PATH.mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  # isort:skip

from dmlc.utils import ensure_dir, format_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot results for model caching vs nocache experiments")
    parser.add_argument("--artifacts_root", type=Path, default=Path("artifacts"), help="Root artifacts directory")
    parser.add_argument(
        "--out_dir", type=Path, default=Path("artifacts/plots"), help="Where to write plots and summaries"
    )
    parser.add_argument("--cache_run_id", type=str, default="", help="Specific run_id to use for cache mode (optional)")
    parser.add_argument("--nocache_run_id", type=str, default="", help="Specific run_id to use for nocache mode (optional)")
    parser.add_argument("--single_run_id", type=str, default="", help="Specific run_id to use for single-worker baseline")
    return parser.parse_args()


def load_rows(paths: Sequence[Path]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path in sorted(paths):
        try:
            with path.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    row["_source"] = str(path)
                    rows.append(row)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[warn] failed to read {path}: {exc}", file=sys.stderr)
    return rows


def select_run_id(rows: List[Dict[str, str]], desired: str) -> str:
    run_ids = sorted({row.get("run_id", "") for row in rows if row.get("run_id")})
    if desired:
        if desired not in run_ids:
            if run_ids:
                print(
                    f"[warn] desired run_id '{desired}' not found. Using latest available: {run_ids[-1]}",
                    file=sys.stderr,
                )
                return run_ids[-1]
            print(f"[warn] desired run_id '{desired}' not found and no runs available.", file=sys.stderr)
            return ""
        return desired
    return run_ids[-1] if run_ids else ""


def to_int(row: Dict[str, str], key: str, default: int = 0) -> int:
    try:
        return int(float(row.get(key, "")))
    except Exception:
        return default


def to_float(row: Dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, ""))
    except Exception:
        return float("nan")


def aggregate_bandwidth(rows: List[Dict[str, str]], run_id: str) -> List[Tuple[int, int]]:
    per_round: Dict[int, int] = defaultdict(int)
    for row in rows:
        if run_id and row.get("run_id") != run_id:
            continue
        if row.get("role") != "worker":
            continue
        if row.get("event") not in {"fetch_model", "send_update"}:
            continue
        round_idx = to_int(row, "round", -1)
        if round_idx < 0:
            continue
        per_round[round_idx] += to_int(row, "bytes_recv", 0)
    return sorted(per_round.items(), key=lambda kv: kv[0])


def aggregate_train_loss(rows: List[Dict[str, str]], run_id: str) -> List[Tuple[int, float]]:
    per_round: Dict[int, List[float]] = defaultdict(list)
    for row in rows:
        if run_id and row.get("run_id") != run_id:
            continue
        if row.get("event") != "train_step":
            continue
        round_idx = to_int(row, "round", -1)
        loss_val = to_float(row, "loss")
        if round_idx < 0 or loss_val != loss_val:  # NaN check
            continue
        per_round[round_idx].append(loss_val)
    aggregated: List[Tuple[int, float]] = []
    for rnd, losses in per_round.items():
        if losses:
            aggregated.append((rnd, sum(losses) / len(losses)))
    return sorted(aggregated, key=lambda kv: kv[0])


def aggregate_val_loss(rows: List[Dict[str, str]], run_id: str) -> List[Tuple[int, float]]:
    points: List[Tuple[int, float]] = []
    for row in rows:
        if run_id and row.get("run_id") != run_id:
            continue
        if row.get("event") != "val_epoch_end":
            continue
        round_idx = to_int(row, "round", -1)
        val_loss = to_float(row, "val_loss")
        if round_idx < 0 or val_loss != val_loss:
            continue
        points.append((round_idx, val_loss))
    return sorted(points, key=lambda kv: kv[0])


def plot_bandwidth(data: Dict[str, List[Tuple[int, int]]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    plotted = False
    for mode, series in data.items():
        if not series:
            continue
        rounds = [r for r, _ in series]
        mib = [b / (1024 * 1024) for _, b in series]
        ax.plot(rounds, mib, marker="o", label=mode)
        plotted = True
    if not plotted:
        ax.text(0.5, 0.5, "No bandwidth data available", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Round")
    ax.set_ylabel("Server → worker bytes (MiB)")
    ax.set_title("Bandwidth per round")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[ok] wrote {out_path}")


def plot_loss_curves(data: Dict[str, List[Tuple[int, float]]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    plotted = False
    for label, series in data.items():
        if not series:
            continue
        xs = [x for x, _ in series]
        ys = [y for _, y in series]
        ax.plot(xs, ys, marker="o", label=label)
        plotted = True
    if not plotted:
        ax.text(0.5, 0.5, "No loss data available", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Round / Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss comparison")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[ok] wrote {out_path}")


def write_bandwidth_summary(summary_path: Path, data: Dict[str, Dict[str, object]]) -> None:
    lines = [
        "# Total Bandwidth Summary",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| mode | run_id | rounds | total_bytes | total_MiB |",
        "| --- | --- | --- | --- | --- |",
    ]
    for mode, info in data.items():
        run_id = info.get("run_id", "") or "N/A"
        per_round: List[Tuple[int, int]] = info.get("per_round", [])
        total_bytes = sum(b for _, b in per_round)
        rounds = len(per_round)
        lines.append(
            f"| {mode} | {run_id} | {rounds} | {total_bytes} | {total_bytes / (1024 * 1024):.2f} |"
        )
    lines.append("")
    lines.append("Per-round breakdown:")
    for mode, info in data.items():
        lines.append(f"- {mode}:")
        per_round: List[Tuple[int, int]] = info.get("per_round", [])
        if not per_round:
            lines.append("  - no data found")
            continue
        for rnd, val in per_round:
            lines.append(f"  - round {rnd}: {format_bytes(val)}")

    ensure_dir(summary_path.parent)
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[ok] wrote {summary_path}")


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)

    # Load distributed metrics.
    mode_data: Dict[str, Dict[str, object]] = {}
    loss_series: Dict[str, List[Tuple[int, float]]] = {}
    bandwidth_series: Dict[str, List[Tuple[int, int]]] = {}

    for mode, desired_run_id in (("cache", args.cache_run_id), ("nocache", args.nocache_run_id)):
        mode_dir = args.artifacts_root / f"distributed_{mode}"
        worker_files = list(mode_dir.glob(f"metrics_worker*_{mode}*.csv"))
        rows = load_rows(worker_files)
        if not rows:
            print(f"[warn] no worker metrics found for mode={mode} under {mode_dir}", file=sys.stderr)
            mode_data[mode] = {"run_id": "", "per_round": []}
            bandwidth_series[mode] = []
            loss_series[f"{mode} (train loss)"] = []
            continue
        run_id = select_run_id(rows, desired_run_id)
        filtered_rows = [r for r in rows if not run_id or r.get("run_id") == run_id]

        per_round_bw = aggregate_bandwidth(filtered_rows, run_id)
        per_round_loss = aggregate_train_loss(filtered_rows, run_id)

        mode_data[mode] = {"run_id": run_id, "per_round": per_round_bw}
        bandwidth_series[mode] = per_round_bw
        loss_series[f"{mode} (train loss)"] = per_round_loss
        print(f"[info] mode={mode} using run_id={run_id or 'unknown'} rounds={len(per_round_bw)}")

    # Load single-worker baseline (optional).
    single_dir = args.artifacts_root / "single"
    single_files = list(single_dir.glob("metrics*.csv"))
    single_rows = load_rows(single_files)
    if single_rows:
        single_run_id = select_run_id(single_rows, args.single_run_id)
        filtered_single = [r for r in single_rows if not single_run_id or r.get("run_id") == single_run_id]
        val_loss = aggregate_val_loss(filtered_single, single_run_id)
        if not val_loss:
            val_loss = aggregate_train_loss(filtered_single, single_run_id)
        loss_series["single (val/train loss)"] = val_loss
        print(f"[info] single-worker using run_id={single_run_id or 'unknown'} points={len(val_loss)}")
    else:
        print(f"[warn] no single-worker metrics found under {single_dir}", file=sys.stderr)

    plot_bandwidth(bandwidth_series, out_dir / "bandwidth_per_round.png")
    plot_loss_curves(loss_series, out_dir / "loss_curves.png")
    write_bandwidth_summary(out_dir / "total_bandwidth_summary.md", mode_data)


if __name__ == "__main__":
    main()
