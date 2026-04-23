"""
Evaluate saved range/velocity models at separation sweep: 1, 3, 5.

For each separation value:
- range task: sep_r = s, sep_v = 0
- velocity task: sep_r = 0, sep_v = s

Both tasks are generated and evaluated (joint sampling per accepted sample).
Default uses 30 accepted samples per separation.
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import build_joint_dataset_unresolved_range_velocity as joint
from train_ml_joint_baseline_unresolved import MLPFeat, PatchCNNWithSNR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved models on separation sweep")
    parser.add_argument("--snr-db", type=float, nargs="+", default=[0.0, 12.0], help="Generation SNR list")
    parser.add_argument("--num-samples", type=int, default=50, help="Accepted samples per separation")
    parser.add_argument("--separations", type=float, nargs="+", default=[1.0, 3.0, 5.0], help="Separation list")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int, default=6000)
    parser.add_argument("--progress-every", type=int, default=10, help="Progress log interval by accepted samples")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--range-mlp", type=str, default="joint_ml_range_mlp.pt")
    parser.add_argument("--range-cnn", type=str, default="joint_ml_range_cnn.pt")
    parser.add_argument("--velocity-mlp", type=str, default="joint_ml_velocity_mlp.pt")
    parser.add_argument("--velocity-cnn", type=str, default="joint_ml_velocity_cnn.pt")
    parser.add_argument("--out-csv", type=str, default="sep_sweep_eval_summary.csv")
    return parser.parse_args()


def assert_models_exist(paths: List[str]) -> None:
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("Missing model checkpoint(s):\n" + "\n".join(missing))


def load_ckpt(path: str) -> Dict:
    return torch.load(path, map_location="cpu")


def generate_rows_for_sep(
    num_samples: int,
    snr_db: float,
    seed: int,
    max_attempts: int,
    sep: float,
    progress_every: int,
) -> Tuple[List[Dict], List[Dict]]:
    rng = np.random.RandomState(seed + int(sep * 1000))
    np.random.seed(seed + int(sep * 1000))
    param = joint.base.make_default_param()
    constellation = np.squeeze(joint.base.qammod_gray(param.M_QAM))
    range_case = joint.base.CaseConfig(f"range_sep_{sep:g}", float(sep), 0.0)
    vel_case = joint.base.CaseConfig(f"vel_sep_{sep:g}", 0.0, float(sep))

    rows_r: List[Dict] = []
    rows_v: List[Dict] = []
    attempts = 0
    t0 = time.perf_counter()
    while len(rows_r) < num_samples and attempts < max_attempts:
        attempts += 1
        local_seed = int(seed + attempts + rng.randint(0, 1_000_000))
        out = joint.try_generate_joint_sample(
            param=param,
            constellation=constellation,
            seed=local_seed,
            snr_db=snr_db,
            range_case=range_case,
            vel_case=vel_case,
        )
        if out is None:
            continue
        rec_r, rec_v = out
        rows_r.append(rec_r)
        rows_v.append(rec_v)
        k = len(rows_r)
        if progress_every > 0 and (k == 1 or k % progress_every == 0 or k == num_samples):
            elapsed = time.perf_counter() - t0
            remain = num_samples - k
            eta_sec = (elapsed / k) * remain if k > 0 else 0.0
            print(
                f"  progress {k}/{num_samples} | attempts={attempts} | "
                f"accept_rate={k/max(attempts,1):.4f} | elapsed={elapsed:.1f}s | eta={eta_sec:.1f}s"
            )

    if len(rows_r) < num_samples:
        raise RuntimeError(
            f"sep={sep:g}: accepted {len(rows_r)}/{num_samples} only "
            f"(attempts={attempts}, max_attempts={max_attempts})"
        )
    return rows_r, rows_v


def evaluate_task(rows: List[Dict], ckpt_mlp: Dict, ckpt_cnn: Dict, task: str, batch_size: int) -> Dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat2 = np.stack([r["feat2"] for r in rows], axis=0).astype(np.float32)
    patch_diff = np.stack([r["patch_diff"] for r in rows], axis=0).astype(np.float32)[:, None, :, :]
    y = np.array([r["y"] for r in rows], dtype=np.float32)
    snr_db = np.array([r["snr_db"] for r in rows], dtype=np.float32)

    if task == "range":
        true = np.array([r["r_true"] for r in rows], dtype=np.float64)
        coarse = np.array([r["r_coarse"] for r in rows], dtype=np.float64)
        quad = np.array([r["r_quad"] for r in rows], dtype=np.float64)
    else:
        true = np.array([r["v_true"] for r in rows], dtype=np.float64)
        coarse = np.array([r["v_coarse"] for r in rows], dtype=np.float64)
        quad = np.array([r["v_quad"] for r in rows], dtype=np.float64)

    meta = ckpt_mlp["meta"]
    use_snr = bool(meta["use_snr"])
    y_mean = float(meta["y_mean"])
    y_std = max(float(meta["y_std"]), 1e-12)
    snr_mean = float(meta["snr_mean"])
    snr_std = max(float(meta["snr_std"]), 1e-12)

    snr_norm = ((snr_db.astype(np.float64) - snr_mean) / snr_std).astype(np.float32).reshape(-1, 1)
    if use_snr:
        feat_mlp = np.concatenate([feat2, snr_norm], axis=1).astype(np.float32)
    else:
        feat_mlp = feat2

    mlp = MLPFeat(**ckpt_mlp["model_kwargs"]).to(device)
    mlp.load_state_dict(ckpt_mlp["state_dict"])
    mlp.eval()
    cnn = PatchCNNWithSNR(**ckpt_cnn["model_kwargs"]).to(device)
    cnn.load_state_dict(ckpt_cnn["state_dict"])
    cnn.eval()

    loader_mlp = DataLoader(TensorDataset(torch.from_numpy(feat_mlp)), batch_size=batch_size, shuffle=False)
    loader_cnn = DataLoader(
        TensorDataset(torch.from_numpy(patch_diff), torch.from_numpy(snr_norm)),
        batch_size=batch_size,
        shuffle=False,
    )

    with torch.no_grad():
        y_pred_mlp = []
        for (xb,) in loader_mlp:
            y_pred_mlp.append(mlp(xb.to(device)).cpu().numpy())
        y_pred_mlp = np.concatenate(y_pred_mlp, axis=0) * y_std + y_mean

        y_pred_cnn = []
        for xb, s in loader_cnn:
            y_pred_cnn.append(cnn(xb.to(device), s.to(device) if use_snr else None).cpu().numpy())
        y_pred_cnn = np.concatenate(y_pred_cnn, axis=0) * y_std + y_mean

    err_coarse = np.abs(true - coarse)
    err_quad = np.abs(true - quad)
    err_mlp = np.abs(true - (coarse + y_pred_mlp))
    err_cnn = np.abs(true - (coarse + y_pred_cnn))

    return {
        "samples": float(len(rows)),
        "mae_coarse": float(np.mean(err_coarse)),
        "mae_quad": float(np.mean(err_quad)),
        "mae_mlp": float(np.mean(err_mlp)),
        "mae_cnn": float(np.mean(err_cnn)),
        "win_mlp_vs_quad": float(np.mean(err_mlp < err_quad)) * 100.0,
        "win_cnn_vs_quad": float(np.mean(err_cnn < err_quad)) * 100.0,
    }


def main() -> None:
    args = parse_args()
    assert_models_exist([args.range_mlp, args.range_cnn, args.velocity_mlp, args.velocity_cnn])
    ckpt_r_mlp = load_ckpt(args.range_mlp)
    ckpt_r_cnn = load_ckpt(args.range_cnn)
    ckpt_v_mlp = load_ckpt(args.velocity_mlp)
    ckpt_v_cnn = load_ckpt(args.velocity_cnn)

    print("Model files checked: all present.")
    print(
        f"Start sweep: separations={args.separations}, snr_db={args.snr_db}, "
        f"num_samples={args.num_samples}"
    )

    rows_csv: List[str] = []
    rows_csv.append(
        "snr_db,separation,task,samples,mae_coarse,mae_quad,mae_mlp,mae_cnn,win_mlp_vs_quad,win_cnn_vs_quad"
    )

    for snr_db in args.snr_db:
        print(f"\n===== SNR={float(snr_db):g} dB =====")
        for sep in args.separations:
            print(f"\n--- separation={sep:g} ---")
            rows_r, rows_v = generate_rows_for_sep(
                num_samples=args.num_samples,
                snr_db=float(snr_db),
                seed=args.seed,
                max_attempts=args.max_attempts,
                sep=float(sep),
                progress_every=args.progress_every,
            )
            m_r = evaluate_task(rows_r, ckpt_r_mlp, ckpt_r_cnn, task="range", batch_size=args.batch_size)
            m_v = evaluate_task(rows_v, ckpt_v_mlp, ckpt_v_cnn, task="velocity", batch_size=args.batch_size)

            print(
                f"[range]    coarse={m_r['mae_coarse']:.6e} quad={m_r['mae_quad']:.6e} "
                f"mlp={m_r['mae_mlp']:.6e} cnn={m_r['mae_cnn']:.6e}"
            )
            print(
                f"[velocity] coarse={m_v['mae_coarse']:.6e} quad={m_v['mae_quad']:.6e} "
                f"mlp={m_v['mae_mlp']:.6e} cnn={m_v['mae_cnn']:.6e}"
            )

            rows_csv.append(
                f"{float(snr_db)},{sep},range,{int(m_r['samples'])},{m_r['mae_coarse']},{m_r['mae_quad']},"
                f"{m_r['mae_mlp']},{m_r['mae_cnn']},{m_r['win_mlp_vs_quad']},{m_r['win_cnn_vs_quad']}"
            )
            rows_csv.append(
                f"{float(snr_db)},{sep},velocity,{int(m_v['samples'])},{m_v['mae_coarse']},{m_v['mae_quad']},"
                f"{m_v['mae_mlp']},{m_v['mae_cnn']},{m_v['win_mlp_vs_quad']},{m_v['win_cnn_vs_quad']}"
            )

    with open(args.out_csv, "w", encoding="utf-8") as f:
        f.write("\n".join(rows_csv) + "\n")
    print(f"\nSaved summary CSV: {os.path.abspath(args.out_csv)}")
    print("Done.")


if __name__ == "__main__":
    main()
