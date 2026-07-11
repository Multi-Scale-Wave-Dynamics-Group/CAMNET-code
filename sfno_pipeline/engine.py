"""Training, validation, checkpointing, and inference engine."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast

from .config import save_resolved_config
from .data import PhysicalH5Dataset, make_loader
from .metrics import batch_rmse, mse_loss, rollout_acc, rollout_rmse
from .model import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def run_directory(cfg: dict[str, Any], run_name: str | None) -> Path:
    root = Path(cfg["run"].get("output_dir", "outputs_sfno")).expanduser()
    name = run_name or cfg["name"]
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "checkpoints").mkdir(exist_ok=True)
    (path / "inference").mkdir(exist_ok=True)
    return path


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    cfg: dict[str, Any],
    best_metric: float,
) -> None:
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "config": cfg,
        "best_metric": best_metric,
    }
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and checkpoint.get("optimizer_state") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint


def make_optimizer(cfg: dict[str, Any], model: torch.nn.Module) -> torch.optim.Optimizer:
    training = cfg["training"]
    opt_name = training.get("optimizer", "adamw").lower()
    lr = float(training.get("learning_rate", 2.5e-4))
    weight_decay = float(training.get("weight_decay", 0.0))
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {opt_name}")


def make_scheduler(cfg: dict[str, Any], optimizer: torch.optim.Optimizer):
    scheduler = cfg["training"].get("scheduler", "cosine").lower()
    if scheduler == "none":
        return None
    if scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(cfg["training"].get("max_epochs", 1)),
        )
    if scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=float(cfg["training"].get("scheduler_factor", 0.5)),
            patience=int(cfg["training"].get("scheduler_patience", 5)),
        )
    raise ValueError(f"Unsupported scheduler: {scheduler}")


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip: float | None,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_rmse = 0.0
    total_samples = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp):
            pred = model(x)
            loss = mse_loss(pred, y)
        scaler.scale(loss).backward()
        if grad_clip is not None and grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        batch = x.shape[0]
        total_loss += float(loss.detach()) * batch
        total_rmse += float(batch_rmse(pred.detach(), y.detach())) * batch
        total_samples += batch
    return {
        "loss": total_loss / max(total_samples, 1),
        "rmse": total_rmse / max(total_samples, 1),
    }


@torch.no_grad()
def validate_one_epoch(model: torch.nn.Module, loader, device: torch.device, use_amp: bool) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_rmse = 0.0
    total_samples = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast(enabled=use_amp):
            pred = model(x)
            loss = mse_loss(pred, y)
        batch = x.shape[0]
        total_loss += float(loss.detach()) * batch
        total_rmse += float(batch_rmse(pred.detach(), y.detach())) * batch
        total_samples += batch
    return {
        "loss": total_loss / max(total_samples, 1),
        "rmse": total_rmse / max(total_samples, 1),
    }


def fit(cfg: dict[str, Any], run_name: str | None = None, resume: str | None = None) -> Path:
    seed_everything(int(cfg["run"].get("seed", 42)))
    device = get_device(cfg["run"].get("device", "auto"))
    run_dir = run_directory(cfg, run_name)
    save_resolved_config(cfg, run_dir / "resolved_config.yaml")

    train_dataset, train_loader = make_loader(cfg, "train", shuffle=True)
    valid_dataset, valid_loader = make_loader(cfg, "valid", shuffle=False)
    model = build_model(cfg, train_dataset.input_channels, train_dataset.output_channels).to(device)
    optimizer = make_optimizer(cfg, model)
    scheduler = make_scheduler(cfg, optimizer)
    use_amp = bool(cfg["training"].get("amp", False)) and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)
    start_epoch = 0
    best_rmse = float("inf")
    if resume:
        checkpoint = load_checkpoint(resume, model, optimizer, map_location=device)
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_rmse = float(checkpoint.get("best_metric", best_rmse))

    print(f"device={device}")
    print(f"parameters={count_parameters(model):,}")
    history: list[dict[str, Any]] = []
    max_epochs = int(cfg["training"].get("max_epochs", 1))
    grad_clip = cfg["training"].get("grad_clip_norm")
    grad_clip = None if grad_clip is None else float(grad_clip)
    for epoch in range(start_epoch, max_epochs):
        train_logs = train_one_epoch(model, train_loader, optimizer, scaler, device, use_amp, grad_clip)
        valid_logs = validate_one_epoch(model, valid_loader, device, use_amp)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(valid_logs["rmse"])
            else:
                scheduler.step()
        is_best = valid_logs["rmse"] < best_rmse
        if is_best:
            best_rmse = valid_logs["rmse"]
            save_checkpoint(run_dir / "checkpoints" / "best.pt", model, optimizer, epoch, cfg, best_rmse)
        save_checkpoint(run_dir / "checkpoints" / "latest.pt", model, optimizer, epoch, cfg, best_rmse)
        row = {"epoch": epoch, "train": train_logs, "valid": valid_logs, "best": best_rmse}
        history.append(row)
        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_logs['loss']:.6f} train_rmse={train_logs['rmse']:.6f} "
            f"valid_loss={valid_logs['loss']:.6f} valid_rmse={valid_logs['rmse']:.6f}"
        )
        with (run_dir / "training_log.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
    return run_dir


@torch.no_grad()
def autoregressive_rollout(
    model: torch.nn.Module,
    dataset: PhysicalH5Dataset,
    sample_index: int,
    steps: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    if dataset.input_channel_names != dataset.output_channel_names:
        raise ValueError("Autoregressive rollout requires input and output channels to match.")
    model.eval()
    history, targets = dataset.rollout_sample(sample_index, steps)
    predictions = []
    current = history.copy()
    for _ in range(steps):
        x = dataset.compose_model_input(current).unsqueeze(0).to(device)
        pred = model(x).squeeze(0).cpu().numpy()
        predictions.append(pred)
        current = np.concatenate([current[1:], pred[None, ...]], axis=0)
    pred_norm = np.asarray(predictions, dtype=np.float32)
    pred = dataset.denormalize_output(pred_norm)
    targ = dataset.denormalize_output(targets)
    return pred.astype(np.float32), targ.astype(np.float32)


def run_inference(
    cfg: dict[str, Any],
    checkpoint_path: str | Path,
    sample_index: int,
    steps: int,
    run_name: str | None = None,
) -> Path:
    seed_everything(int(cfg["run"].get("seed", 42)))
    device = get_device(cfg["run"].get("device", "auto"))
    run_dir = run_directory(cfg, run_name)
    dataset = PhysicalH5Dataset(cfg, "inference")
    model = build_model(cfg, dataset.input_channels, dataset.output_channels).to(device)
    load_checkpoint(checkpoint_path, model, map_location=device)
    pred, targ = autoregressive_rollout(model, dataset, sample_index, steps, device)
    out_dir = run_dir / "inference" / f"sample_{sample_index:06d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "pred_outputs.npy", pred)
    np.save(out_dir / "targ_outputs.npy", targ)
    np.save(out_dir / "rmse_curves.npy", rollout_rmse(pred, targ))
    np.save(out_dir / "acc_curves.npy", rollout_acc(pred, targ))
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump({"sample_index": sample_index, "steps": steps}, f, indent=2)
    return out_dir
