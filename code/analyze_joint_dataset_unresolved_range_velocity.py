"""
Analyze joint multi-SNR unresolved dataset (.npz) for range or velocity task.

Designed to match the single-SNR workflow style:
- overall dataset sanity
- baseline error stats (coarse vs quadratic)
- per-SNR grouped summary
- saved CSV + plots
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np

RANGE_KEYS = ("r_true", "r_coarse", "r_quad")
VELOCITY_KEYS = ("v_true", "v_coarse", "v_quad")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze joint multi-SNR dataset")
    parser.add_argument(
        "--input",
        type=str,
        default="dataset_unresolved_range_sepR1_sepV0_snr12_15_20.npz",
        help="Input dataset npz path",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="auto",
        choices=("auto", "range", "velocity"),
        help="Task type: auto infer by keys, or set explicitly",
    )
    parser.add_argument(
        "--out-prefix",
        type=str,
        default="joint_dataset_analysis",
        help="Output filename prefix",
    )
    return parser.parse_args()


def infer_task(d: np.lib.npyio.NpzFile, user_task: str) -> str:
    if user_task != "auto":
        return user_task
    has_range = all(k in d for k in RANGE_KEYS)
    has_vel = all(k in d for k in VELOCITY_KEYS)
    if has_range and not has_vel:
        return "range"
    if has_vel and not has_range:
        return "velocity"
    raise ValueError("Cannot infer task from keys. Please set --task range or --task velocity")


def get_targets(d: np.lib.npyio.NpzFile, task: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if task == "range":
        return (
            np.asarray(d["r_true"], dtype=np.float64),
            np.asarray(d["r_coarse"], dtype=np.float64),
            np.asarray(d["r_quad"], dtype=np.float64),
            "m",
        )
    return (
        np.asarray(d["v_true"], dtype=np.float64),
        np.asarray(d["v_coarse"], dtype=np.float64),
        np.asarray(d["v_quad"], dtype=np.float64),
        "m/s",
    )


def summarize_by_snr(snr_db: np.ndarray, err_coarse: np.ndarray, err_quad: np.ndarray) -> Dict[float, Dict[str, float]]:
    out: Dict[float, Dict[str, float]] = {}
    for s in sorted(np.unique(snr_db)):
        m = snr_db == s
        mae_c = float(np.mean(err_coarse[m]))
        mae_q = float(np.mean(err_quad[m]))
        gain_abs = mae_c - mae_q
        gain_pct = gain_abs / (mae_c + 1e-12) * 100.0
        out[float(s)] = {
            "count": int(np.sum(m)),
            "coarse_mae": mae_c,
            "quad_mae": mae_q,
            "quad_gain_abs": gain_abs,
            "quad_gain_pct": gain_pct,
            "quad_win_rate": float(np.mean(err_quad[m] < err_coarse[m])) * 100.0,
            "label_std": float(np.std((err_coarse - err_quad)[m])),
        }
    return out


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    d = np.load(args.input, allow_pickle=True)
    required = ("feat2", "patch_diff", "y", "snr_db", "train_idx", "val_idx", "test_idx")
    missing = [k for k in required if k not in d]
    if missing:
        raise KeyError(f"Missing keys in {args.input}: {missing}")

    task = infer_task(d, args.task)
    true, coarse, quad, unit = get_targets(d, task)
    y = np.asarray(d["y"], dtype=np.float64)
    snr_db = np.asarray(d["snr_db"], dtype=np.float64)
    feat2 = np.asarray(d["feat2"], dtype=np.float64)
    patch_diff = np.asarray(d["patch_diff"], dtype=np.float64)
    train_idx = np.asarray(d["train_idx"], dtype=np.int64)
    val_idx = np.asarray(d["val_idx"], dtype=np.int64)
    test_idx = np.asarray(d["test_idx"], dtype=np.int64)

    err_coarse = np.abs(true - coarse)
    err_quad = np.abs(true - quad)
    summary = summarize_by_snr(snr_db, err_coarse, err_quad)

    print(f"\nDataset: {os.path.abspath(args.input)}")
    print(f"Task: {task}")
    print(f"Samples: N={len(y)}, train/val/test={len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
    print(f"Feature shapes: feat2={feat2.shape}, patch_diff={patch_diff.shape}")
    print(f"SNR set: {sorted(np.unique(snr_db).tolist())}")
    print("\n=== Overall baseline ===")
    print(f"Coarse MAE ({unit}): {float(np.mean(err_coarse)):.6e}")
    print(f"Quadratic MAE ({unit}): {float(np.mean(err_quad)):.6e}")
    print(f"Quadratic win rate: {float(np.mean(err_quad < err_coarse)) * 100.0:.2f}%")

    print("\n=== By SNR ===")
    print("SNR(dB)  count   coarse_mae      quad_mae        gain(%)   quad_win(%)")
    for s in sorted(summary.keys()):
        row = summary[s]
        print(
            f"{s:>6.1f}  {row['count']:>5d}   {row['coarse_mae']:.6e}  "
            f"{row['quad_mae']:.6e}   {row['quad_gain_pct']:>7.2f}   {row['quad_win_rate']:>9.2f}"
        )

    csv_path = f"{args.out_prefix}_{task}_snr_summary.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("snr_db,count,coarse_mae,quad_mae,quad_gain_abs,quad_gain_pct,quad_win_rate,label_std\n")
        for s in sorted(summary.keys()):
            row = summary[s]
            f.write(
                f"{s},{row['count']},{row['coarse_mae']},{row['quad_mae']},{row['quad_gain_abs']},"
                f"{row['quad_gain_pct']},{row['quad_win_rate']},{row['label_std']}\n"
            )
    print(f"[Saved] {os.path.abspath(csv_path)}")

    snrs = np.array(sorted(summary.keys()), dtype=np.float64)
    mae_c = np.array([summary[s]["coarse_mae"] for s in snrs], dtype=np.float64)
    mae_q = np.array([summary[s]["quad_mae"] for s in snrs], dtype=np.float64)
    gain_pct = np.array([summary[s]["quad_gain_pct"] for s in snrs], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(snrs, mae_c, "o-", label="coarse")
    axes[0].plot(snrs, mae_q, "s-", label="quadratic")
    axes[0].set_title(f"{task}: baseline MAE vs SNR")
    axes[0].set_xlabel("SNR (dB)")
    axes[0].set_ylabel(f"MAE ({unit})")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(snrs, gain_pct, "o-", color="tab:green")
    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    axes[1].set_title("Quadratic gain over coarse")
    axes[1].set_xlabel("SNR (dB)")
    axes[1].set_ylabel("Gain (%)")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    png_path = f"{args.out_prefix}_{task}_snr_plots.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {os.path.abspath(png_path)}")


if __name__ == "__main__":
    main()
