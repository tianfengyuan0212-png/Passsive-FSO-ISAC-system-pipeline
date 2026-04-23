"""
Train/eval MLP + CNN on joint multi-SNR unresolved dataset.

Supports:
- range task dataset (r_true/r_coarse/r_quad)
- velocity task dataset (v_true/v_coarse/v_quad)

SNR feature usage is configurable by switch (default ON):
- MLP: concatenate snr_norm to feature vector
- CNN: concatenate snr_norm after convolution embedding
"""
from __future__ import annotations

import argparse
import os
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DATASET_DEFAULT = "dataset_unresolved_velocity_sepR0_sepV1_snr12_15_20.npz"
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3


class MLPFeat(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PatchCNNWithSNR(nn.Module):
    def __init__(self, h: int, w: int, use_snr: bool):
        super().__init__()
        self.use_snr = use_snr
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        h2, w2 = h // 4, w // 4
        embed_dim = 32 * h2 * w2
        in_fc = embed_dim + (1 if use_snr else 0)
        self.fc = nn.Sequential(
            nn.Linear(in_fc, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, patch: torch.Tensor, snr: torch.Tensor | None = None) -> torch.Tensor:
        z = self.conv(patch)
        z = torch.flatten(z, start_dim=1)
        if self.use_snr:
            if snr is None:
                raise ValueError("snr input is required when use_snr=True")
            z = torch.cat([z, snr], dim=1)
        return self.fc(z).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DATASET_DEFAULT, help="Path to .npz from build script")
    parser.add_argument("--task", default="auto", choices=("auto", "range", "velocity"))
    parser.add_argument("--seed", type=int, default=42, help="Torch/numpy seed for training")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--use-snr", dest="use_snr", action="store_true", default=True)
    parser.add_argument("--no-use-snr", dest="use_snr", action="store_false")
    parser.add_argument("--save-models", dest="save_models", action="store_true", default=True)
    parser.add_argument("--no-save-models", dest="save_models", action="store_false")
    parser.add_argument(
        "--save-dir",
        type=str,
        default=".",
        help="Directory to save trained model checkpoints",
    )
    parser.add_argument(
        "--save-prefix",
        type=str,
        default="joint_ml",
        help="Filename prefix for saved model checkpoints",
    )
    return parser.parse_args()


def infer_task(d: np.lib.npyio.NpzFile, user_task: str) -> str:
    if user_task != "auto":
        return user_task
    has_range = all(k in d for k in ("r_true", "r_coarse", "r_quad"))
    has_vel = all(k in d for k in ("v_true", "v_coarse", "v_quad"))
    if has_range and not has_vel:
        return "range"
    if has_vel and not has_range:
        return "velocity"
    raise ValueError("Cannot infer task from dataset keys. Please set --task range or --task velocity")


def train_epoch_mlp(model, loader, optimizer, loss_fn, device) -> None:
    model.train()
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()


def eval_mse_mlp(model, loader, device) -> float:
    model.eval()
    sse = 0.0
    n = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            sse += float((pred - yb).pow(2).sum().item())
            n += len(yb)
    return sse / max(n, 1)


def train_epoch_cnn(model, loader, optimizer, loss_fn, device, use_snr: bool) -> None:
    model.train()
    for patch, snr, yb in loader:
        patch, snr, yb = patch.to(device), snr.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(patch, snr if use_snr else None)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()


def eval_mse_cnn(model, loader, device, use_snr: bool) -> float:
    model.eval()
    sse = 0.0
    n = 0
    with torch.no_grad():
        for patch, snr, yb in loader:
            patch, snr, yb = patch.to(device), snr.to(device), yb.to(device)
            pred = model(patch, snr if use_snr else None)
            sse += float((pred - yb).pow(2).sum().item())
            n += len(yb)
    return sse / max(n, 1)


@torch.no_grad()
def predict_mlp(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for xb, _ in loader:
        out.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def predict_cnn(model, loader, device, use_snr: bool) -> np.ndarray:
    model.eval()
    out = []
    for patch, snr, _ in loader:
        patch, snr = patch.to(device), snr.to(device)
        out.append(model(patch, snr if use_snr else None).cpu().numpy())
    return np.concatenate(out, axis=0)


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    d = np.load(args.dataset, allow_pickle=True)
    required = ("feat2", "patch_diff", "y", "snr_db", "train_idx", "val_idx", "test_idx")
    missing = [k for k in required if k not in d]
    if missing:
        raise KeyError(f"Missing key(s) in dataset: {missing}")

    task = infer_task(d, args.task)
    if task == "range":
        true = np.asarray(d["r_true"], dtype=np.float64)
        coarse = np.asarray(d["r_coarse"], dtype=np.float64)
        quad = np.asarray(d["r_quad"], dtype=np.float64)
        metric_name = "range"
        metric_unit = "m"
    else:
        true = np.asarray(d["v_true"], dtype=np.float64)
        coarse = np.asarray(d["v_coarse"], dtype=np.float64)
        quad = np.asarray(d["v_quad"], dtype=np.float64)
        metric_name = "velocity"
        metric_unit = "m/s"

    feat2 = np.asarray(d["feat2"], dtype=np.float32)
    patch_diff = np.asarray(d["patch_diff"], dtype=np.float32)
    if patch_diff.ndim == 3:
        patch_diff = patch_diff[:, None, :, :]
    y = np.asarray(d["y"], dtype=np.float32)
    snr_db = np.asarray(d["snr_db"], dtype=np.float32)

    i_tr = np.asarray(d["train_idx"], dtype=np.int64)
    i_va = np.asarray(d["val_idx"], dtype=np.int64)
    i_te = np.asarray(d["test_idx"], dtype=np.int64)

    y_tr_raw = y[i_tr].astype(np.float64)
    y_mean = float(np.mean(y_tr_raw))
    y_std = max(float(np.std(y_tr_raw)), 1e-12)
    y_norm = ((y.astype(np.float64) - y_mean) / y_std).astype(np.float32)

    snr_tr_raw = snr_db[i_tr].astype(np.float64)
    snr_mean = float(np.mean(snr_tr_raw))
    snr_std = max(float(np.std(snr_tr_raw)), 1e-12)
    snr_norm = ((snr_db.astype(np.float64) - snr_mean) / snr_std).astype(np.float32).reshape(-1, 1)

    if args.use_snr:
        feat_mlp = np.concatenate([feat2, snr_norm], axis=1).astype(np.float32)
    else:
        feat_mlp = feat2

    def take(a: np.ndarray, ind: np.ndarray) -> np.ndarray:
        return a[ind]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dataset: {os.path.abspath(args.dataset)}")
    print(f"Task: {task}, metric={metric_name} ({metric_unit})")
    print(f"Device: {device}")
    print(f"train/val/test = {len(i_tr)}/{len(i_va)}/{len(i_te)}")
    print(f"use_snr = {args.use_snr} (default on)")
    print(f"Label z-score stats from train: mean={y_mean:.8e}, std={y_std:.8e}")
    print(f"SNR z-score stats from train: mean={snr_mean:.8e}, std={snr_std:.8e}")
    print(f"save_models = {args.save_models}")

    # MLP
    mlp = MLPFeat(in_dim=feat_mlp.shape[1]).to(device)
    opt_mlp = torch.optim.Adam(mlp.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    tr_mlp = DataLoader(
        TensorDataset(torch.from_numpy(take(feat_mlp, i_tr)), torch.from_numpy(take(y_norm, i_tr))),
        batch_size=args.batch_size,
        shuffle=True,
    )
    va_mlp = DataLoader(
        TensorDataset(torch.from_numpy(take(feat_mlp, i_va)), torch.from_numpy(take(y_norm, i_va))),
        batch_size=args.batch_size,
    )
    te_mlp = DataLoader(
        TensorDataset(torch.from_numpy(take(feat_mlp, i_te)), torch.from_numpy(take(y_norm, i_te))),
        batch_size=args.batch_size,
    )

    print("Training MLP...")
    for ep in range(args.epochs):
        train_epoch_mlp(mlp, tr_mlp, opt_mlp, loss_fn, device)
        vloss = eval_mse_mlp(mlp, va_mlp, device)
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"  epoch {ep+1}/{args.epochs} val_mse={vloss:.6e}")

    y_pred_mlp = predict_mlp(mlp, te_mlp, device) * y_std + y_mean

    # CNN
    _, _, h, w = patch_diff.shape
    cnn = PatchCNNWithSNR(h, w, use_snr=args.use_snr).to(device)
    opt_cnn = torch.optim.Adam(cnn.parameters(), lr=args.lr)

    tr_cnn = DataLoader(
        TensorDataset(
            torch.from_numpy(take(patch_diff, i_tr)),
            torch.from_numpy(take(snr_norm, i_tr)),
            torch.from_numpy(take(y_norm, i_tr)),
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )
    va_cnn = DataLoader(
        TensorDataset(
            torch.from_numpy(take(patch_diff, i_va)),
            torch.from_numpy(take(snr_norm, i_va)),
            torch.from_numpy(take(y_norm, i_va)),
        ),
        batch_size=args.batch_size,
    )
    te_cnn = DataLoader(
        TensorDataset(
            torch.from_numpy(take(patch_diff, i_te)),
            torch.from_numpy(take(snr_norm, i_te)),
            torch.from_numpy(take(y_norm, i_te)),
        ),
        batch_size=args.batch_size,
    )

    print("Training CNN...")
    for ep in range(args.epochs):
        train_epoch_cnn(cnn, tr_cnn, opt_cnn, loss_fn, device, use_snr=args.use_snr)
        vloss = eval_mse_cnn(cnn, va_cnn, device, use_snr=args.use_snr)
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"  epoch {ep+1}/{args.epochs} val_mse={vloss:.6e}")

    y_pred_cnn = predict_cnn(cnn, te_cnn, device, use_snr=args.use_snr) * y_std + y_mean

    # Metrics on test
    true_te = take(true, i_te)
    coarse_te = take(coarse, i_te)
    quad_te = take(quad, i_te)

    err_coarse = np.abs(true_te - coarse_te)
    err_quad = np.abs(true_te - quad_te)
    est_mlp = coarse_te + y_pred_mlp
    est_cnn = coarse_te + y_pred_cnn
    err_mlp = np.abs(true_te - est_mlp)
    err_cnn = np.abs(true_te - est_cnn)

    mae_coarse = float(np.mean(err_coarse))
    mae_quad = float(np.mean(err_quad))
    mae_mlp = float(np.mean(err_mlp))
    mae_cnn = float(np.mean(err_cnn))
    impr_mlp = (mae_quad - mae_mlp) / (mae_quad + 1e-12) * 100.0
    impr_cnn = (mae_quad - mae_cnn) / (mae_quad + 1e-12) * 100.0

    print("\n=== Test metrics ===")
    print(f"Coarse MAE ({metric_unit}):    {mae_coarse:.6e}")
    print(f"Quadratic MAE ({metric_unit}): {mae_quad:.6e}")
    print(f"MLP MAE ({metric_unit}):       {mae_mlp:.6e} (vs quad {impr_mlp:+.2f}%)")
    print(f"CNN MAE ({metric_unit}):       {mae_cnn:.6e} (vs quad {impr_cnn:+.2f}%)")
    print(f"Win rate MLP vs quad: {float(np.mean(err_mlp < err_quad)) * 100.0:.2f}%")
    print(f"Win rate CNN vs quad: {float(np.mean(err_cnn < err_quad)) * 100.0:.2f}%")

    # Per-SNR quick report
    snr_te = take(snr_db, i_te).astype(np.float64)
    print("\n=== By SNR (test MAE) ===")
    print("SNR(dB)  coarse        quad          mlp           cnn")
    for s in sorted(np.unique(snr_te)):
        m = snr_te == s
        print(
            f"{s:>6.1f}  {float(np.mean(err_coarse[m])):.6e}  {float(np.mean(err_quad[m])):.6e}  "
            f"{float(np.mean(err_mlp[m])):.6e}  {float(np.mean(err_cnn[m])):.6e}"
        )

    y_te = take(y, i_te).astype(np.float64)
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.scatter(y_te, y_pred_mlp, s=10, alpha=0.5)
    lim = max(float(np.max(np.abs(y_te))), float(np.max(np.abs(y_pred_mlp)))) * 1.05
    ax.plot([-lim, lim], [-lim, lim], "k--", linewidth=1)
    ax.set_xlabel("True residual")
    ax.set_ylabel("Pred residual (MLP)")
    ax.set_title(f"{task} MLP residual scatter")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p1 = f"joint_ml_{task}_mlp_scatter.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    print(f"Saved {os.path.abspath(p1)}")

    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    ax.hist(err_coarse, bins=40, alpha=0.45, label="coarse", density=True)
    ax.hist(err_quad, bins=40, alpha=0.45, label="quadratic", density=True)
    ax.hist(err_mlp, bins=40, alpha=0.45, label="MLP", density=True)
    ax.hist(err_cnn, bins=40, alpha=0.45, label="CNN", density=True)
    ax.set_xlabel(f"|{metric_name} error| ({metric_unit})")
    ax.set_title(f"{task} error distribution (test)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p2 = f"joint_ml_{task}_error_hist.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    print(f"Saved {os.path.abspath(p2)}")

    if args.save_models:
        os.makedirs(args.save_dir, exist_ok=True)
        common_meta = {
            "task": task,
            "metric_name": metric_name,
            "metric_unit": metric_unit,
            "dataset": os.path.abspath(args.dataset),
            "use_snr": bool(args.use_snr),
            "seed": int(args.seed),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "y_mean": float(y_mean),
            "y_std": float(y_std),
            "snr_mean": float(snr_mean),
            "snr_std": float(snr_std),
            "test_mae": {
                "coarse": float(mae_coarse),
                "quad": float(mae_quad),
                "mlp": float(mae_mlp),
                "cnn": float(mae_cnn),
            },
        }

        mlp_ckpt = {
            "model_name": "MLPFeat",
            "model_kwargs": {"in_dim": int(feat_mlp.shape[1])},
            "state_dict": mlp.state_dict(),
            "meta": common_meta,
        }
        cnn_ckpt = {
            "model_name": "PatchCNNWithSNR",
            "model_kwargs": {"h": int(h), "w": int(w), "use_snr": bool(args.use_snr)},
            "state_dict": cnn.state_dict(),
            "meta": common_meta,
        }

        mlp_path = os.path.join(args.save_dir, f"{args.save_prefix}_{task}_mlp.pt")
        cnn_path = os.path.join(args.save_dir, f"{args.save_prefix}_{task}_cnn.pt")
        torch.save(mlp_ckpt, mlp_path)
        torch.save(cnn_ckpt, cnn_path)
        print(f"Saved model: {os.path.abspath(mlp_path)}")
        print(f"Saved model: {os.path.abspath(cnn_path)}")

    print("\nDone.")


if __name__ == "__main__":
    main()
