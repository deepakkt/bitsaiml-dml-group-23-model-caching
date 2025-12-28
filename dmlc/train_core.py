"""
Reusable training utilities for single-worker and distributed scripts.
"""

from typing import Dict, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from dmlc.metrics import MetricsLogger


def build_dataloaders(train_ds, val_ds, batch_size: int, seed: int, num_workers: int = 0) -> Tuple[DataLoader, DataLoader]:
    """
    Create deterministic DataLoaders. Shuffling uses a seeded generator for repeatability.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> Tuple[float, float]:
    """
    Compute mean loss and accuracy over the provided loader without gradients.
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    with torch.no_grad():
        for tokens, labels in loader:
            tokens = tokens.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(tokens)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_examples += labels.size(0)
    avg_loss = total_loss / max(total_examples, 1)
    accuracy = total_correct / max(total_examples, 1)
    model.train()
    return avg_loss, accuracy


def train_single_loop(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float,
    epochs: int,
    max_steps: int,
    logger: MetricsLogger,
    run_id: str,
) -> Dict[str, float]:
    """
    Minimal training loop for the baseline single-worker run.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr)

    global_step = 0
    last_val = {"loss": 0.0, "accuracy": 0.0}
    for epoch in range(epochs):
        for batch_idx, (tokens, labels) in enumerate(train_loader):
            global_step += 1
            tokens = tokens.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(tokens)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            # Light-touch logging so the metrics file remains compact.
            if global_step == 1 or global_step % 10 == 0:
                logger.log(
                    {
                        "run_id": run_id,
                        "mode": "single",
                        "role": "single",
                        "worker_id": "single",
                        "round": epoch,
                        "step": global_step,
                        "loss": float(loss.item()),
                        "bytes_sent": 0,
                        "bytes_recv": 0,
                        "event": "train_step",
                    }
                )

            if max_steps and global_step >= max_steps:
                break

        # Evaluate at the end of each epoch to show progress.
        val_loss, val_acc = evaluate(model, val_loader, device, criterion)
        last_val = {"loss": val_loss, "accuracy": val_acc}
        logger.log(
            {
                "run_id": run_id,
                "mode": "single",
                "role": "single",
                "worker_id": "single",
                "round": epoch,
                "step": global_step,
                "val_loss": float(val_loss),
                "val_accuracy": float(val_acc),
                "event": "val_epoch_end",
            }
        )

        if max_steps and global_step >= max_steps:
            break

    return last_val
