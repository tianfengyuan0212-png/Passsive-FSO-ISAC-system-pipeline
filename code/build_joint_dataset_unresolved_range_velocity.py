"""
Joint offline dataset builder: same main-target draw, two interference geometries.

* Task A (range refinement): SEP_R=1, SEP_V=0  — label y_r = r_true - r_coarse
* Task B (velocity refinement): SEP_R=0, SEP_V=1 — label y_v = v_true - v_coarse

Single simulation of the single-target case per accepted sample; shared reference peak
for both interference trials. Saves two .npz files with fixed stratified train/val/test
indices (70/15/15, balanced per SNR). No training.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

import pretest_near_far_interference_only as base
from rv_refine_data_v2 import sample_single_target_param

logger = logging.getLogger(__name__)

RANDOM_SEED = 42
NUM_SAMPLES = 1000
SNR_LEVELS = (12.0, 15.0, 20.0)
# Balanced counts: 333 + 333 + 334 = 1000
SNR_COUNTS = {12.0: 333, 15.0: 333, 20.0: 334}

RANGE_SEP_R = 1.0
RANGE_SEP_V = 0.0
VEL_SEP_R = 0.0
VEL_SEP_V = 1.0

PATCH_SIZE = base.PATCH_SIZE

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
# Per-SNR split counts (sum to 333 or 334)
STRATIFIED_SPLITS = {
    12.0: (233, 50, 50),
    15.0: (233, 50, 50),
    20.0: (234, 50, 50),
}

MAX_ATTEMPTS = NUM_SAMPLES * 80
PROGRESS_EVERY = 50
# When set to True, logs one INFO message per accepted sample pair (1000 samples may produce thousands of log lines and slow down execution)
LOG_EACH_ACCEPTED_SAMPLE = False

OUTPUT_RANGE_NPZ = "dataset_unresolved_range_sepR1_sepV0_snr12_15_20.npz"
OUTPUT_VELOCITY_NPZ = "dataset_unresolved_velocity_sepR0_sepV1_snr12_15_20.npz"


def _fmt_duration(seconds: float) -> str:
    """Human-readable duration for logs (no sub-second precision)."""
    if not np.isfinite(seconds) or seconds < 0:
        return "—"
    sec = int(round(seconds))
    if sec < 60:
        return f"{sec}s"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{m}m {s}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s"


def normalize_patch_max(patch: np.ndarray) -> np.ndarray:
    p = np.asarray(patch, dtype=np.float64)
    mx = float(np.max(p))
    if mx <= 0:
        return np.zeros_like(p, dtype=np.float32)
    return (p / mx).astype(np.float32)


def compute_structure_metrics(patch_norm: np.ndarray) -> Dict[str, float]:
    h, w = patch_norm.shape
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    yy, xx = np.indices((h, w))
    weight_sum = float(np.sum(patch_norm) + 1e-12)
    centroid_x = float(np.sum(xx * patch_norm) / weight_sum)
    centroid_y = float(np.sum(yy * patch_norm) / weight_sum)
    left = float(np.sum(patch_norm[:, : w // 2]))
    right = float(np.sum(patch_norm[:, w // 2 :]))
    up = float(np.sum(patch_norm[: h // 2, :]))
    down = float(np.sum(patch_norm[h // 2 :, :]))
    lr_asym = (right - left) / (right + left + 1e-12)
    ud_asym = (down - up) / (down + up + 1e-12)
    return {
        "centroid_shift_range": float(centroid_x - cx),
        "centroid_shift_doppler": float(centroid_y - cy),
        "lr_asym": float(lr_asym),
        "ud_asym": float(ud_asym),
    }


def build_single_case(main_r: float, main_v: float, main_theta: float, param) -> List[Tuple[float, float, float]]:
    return [(param.Distance, 0.0, 0.0), (float(main_r), float(main_v), float(main_theta))]


def run_noisy_trial_with_ref_patches(
    snr_db: float,
    param,
    constellation: np.ndarray,
    multi_target: List[Tuple[float, float, float]],
    seed: int,
    ref_center: Optional[Tuple[int, int]] = None,
) -> Optional[Dict]:
    local = base.copy_attrdict(param)
    local.Is_single_target = False
    local.multi_target = multi_target

    np.random.seed(seed)
    num_pilot_symbols = local.num_pilot_symbols
    data_indices_data = np.random.randint(0, local.M_QAM, size=(1, local.M, local.N))
    data_indices = np.repeat(data_indices_data, local.Nt, axis=0)
    x = constellation[data_indices]

    h_sum, h_all = base.channel_matrix(local, seed=seed)
    y = np.zeros((local.Nr, local.M, local.N), dtype=np.complex128)
    for m in range(local.M):
        for n in range(local.N):
            y[:, m, n] = h_sum[:, :, m, n] @ x[:, m, n]

    signal_power = np.mean(np.abs(y) ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (np.random.randn(*y.shape) + 1j * np.random.randn(*y.shape))
    y_noisy = y + noise

    xp = x[:, :num_pilot_symbols, :]
    yp = y_noisy[:, :num_pilot_symbols, :]

    h_pilot_los = base.estimate_channel(yp, xp, local)
    h_nlos = h_pilot_los - h_all[0, :, :, :num_pilot_symbols, :]
    yp_nlos = np.zeros((local.Nr, num_pilot_symbols, local.N), dtype=np.complex128)
    for m in range(num_pilot_symbols):
        for n in range(local.N):
            yp_nlos[:, m, n] = h_nlos[:, :, m, n] @ xp[:, m, n]

    g_nlos = base.estimate_channel_with_pilots_pointwise(xp, yp_nlos)
    h_rv_nlos = base.compute_2d_range_doppler_spectrum(g_nlos, local.N_I, local.M_I_pilot)
    spectrum_2d = np.sum(np.abs(h_rv_nlos) ** 2, axis=(0, 1))

    det_mask, _, _ = base.os_cfar_2d(
        spectrum_2d,
        guard_d=6,
        guard_r=8,
        train_d=8,
        train_r=16,
        alpha=8,
        k_frac=0.75,
    )
    targets_coarse = base.extract_targets_from_cfar_new(
        det_mask,
        spectrum_2d,
        min_area=40,
        max_targets=None,
        use_energy_filter=True,
        energy_quantile=0.95,
        energy_factor=3,
    )

    h_rv_nlos_high = base.compute_2d_range_doppler_spectrum(
        g_nlos,
        local.N_I * base.SCALE_R,
        local.M_I_pilot * base.SCALE_D,
    )
    spectrum_2d_high = np.sum(np.abs(h_rv_nlos_high) ** 2, axis=(0, 1))
    refined_targets = base.refine_targets_on_highres_rdm(
        targets_coarse,
        spectrum_2d_high,
        scale_d=base.SCALE_D,
        scale_r=base.SCALE_R,
        margin_d=15,
        margin_r=15,
    )
    if len(refined_targets) == 0:
        return None

    main_r_true, main_v_true = multi_target[1][0], multi_target[1][1]
    delta_r, delta_v = base.compute_delta_r_v(local)
    best_idx = None
    best_score = np.inf
    for i, tgt in enumerate(refined_targets):
        r_idx = tgt["range_idx_hi"]
        v_idx = tgt["doppler_idx_hi"]
        r_est = r_idx * local.c / (local.N_I * base.SCALE_R * local.delta_f)
        v_est = v_idx * local.c / (local.T * local.M_I_pilot * base.SCALE_D * local.fc)
        score = abs(r_est - main_r_true) / (delta_r + 1e-12) + abs(v_est - main_v_true) / (delta_v + 1e-12)
        if score < best_score:
            best_score = score
            best_idx = i

    if best_idx is None:
        return None

    tgt_main = refined_targets[best_idx]
    r_idx_main = int(tgt_main["range_idx_hi"])
    v_idx_main = int(tgt_main["doppler_idx_hi"])
    r_coarse = r_idx_main * local.c / (local.N_I * base.SCALE_R * local.delta_f)
    v_coarse = v_idx_main * local.c / (local.T * local.M_I_pilot * base.SCALE_D * local.fc)

    err_r = abs(r_coarse - main_r_true)
    err_v = abs(v_coarse - main_v_true)
    err_r_delta = err_r / (delta_r + 1e-12)
    err_v_delta = err_v / (delta_v + 1e-12)
    if err_r_delta > base.ASSOC_TOL_R * 4 or err_v_delta > base.ASSOC_TOL_V * 4:
        return None

    patch_self = base.crop_patch_around_peak(spectrum_2d_high, v_idx_main, r_idx_main, patch_size=PATCH_SIZE)
    patch_self_norm = normalize_patch_max(patch_self)

    r_quad_idx, v_quad_idx = base.quadratic_fit_refine(
        spectrum_2d_high,
        v_idx_main,
        r_idx_main,
        window_size=3,
    )
    r_quad = float(r_quad_idx * local.c / (local.N_I * base.SCALE_R * local.delta_f))
    v_quad = float(v_quad_idx * local.c / (local.T * local.M_I_pilot * base.SCALE_D * local.fc))

    out: Dict = {
        "main_r_true": float(main_r_true),
        "main_v_true": float(main_v_true),
        "r_coarse": float(r_coarse),
        "v_coarse": float(v_coarse),
        "r_quad": float(r_quad),
        "v_quad": float(v_quad),
        "patch_self_norm": patch_self_norm,
        "r_idx_hi": r_idx_main,
        "v_idx_hi": v_idx_main,
    }

    if ref_center is not None:
        rr, vr = int(ref_center[0]), int(ref_center[1])
        patch_ref = base.crop_patch_around_peak(spectrum_2d_high, vr, rr, patch_size=PATCH_SIZE)
        out["patch_ref_single_norm"] = normalize_patch_max(patch_ref)

    return out


def try_generate_joint_sample(
    param,
    constellation: np.ndarray,
    seed: int,
    snr_db: float,
    range_case: base.CaseConfig,
    vel_case: base.CaseConfig,
) -> Optional[Tuple[Dict, Dict]]:
    np.random.seed(seed)
    main_r, main_v, main_theta, _ = sample_single_target_param(
        param,
        theta_tx_deg=base.THETA_TX_DEG,
        theta_rx_deg=base.THETA_RX_DEG,
        v_range=base.V_RANGE,
    )
    dir_pref = int(np.random.choice([-1, 1]))

    multi_range = None
    for dir_r in [dir_pref, -dir_pref]:
        mt, _ = base.build_two_target_case_from_main(
            range_case, param, main_r, main_v, main_theta, dir_r=dir_r
        )
        if base.case_target_valid(mt, param):
            multi_range = mt
            break
    if multi_range is None:
        return None

    multi_vel = None
    for dir_r in [dir_pref, -dir_pref]:
        mt, _ = base.build_two_target_case_from_main(
            vel_case, param, main_r, main_v, main_theta, dir_r=dir_r
        )
        if base.case_target_valid(mt, param):
            multi_vel = mt
            break
    if multi_vel is None:
        return None

    single_mt = build_single_case(main_r, main_v, main_theta, param)
    out_s = run_noisy_trial_with_ref_patches(snr_db, param, constellation, single_mt, seed, ref_center=None)
    if out_s is None:
        return None
    ref_center = (out_s["r_idx_hi"], out_s["v_idx_hi"])

    out_r = run_noisy_trial_with_ref_patches(
        snr_db, param, constellation, multi_range, seed, ref_center=ref_center
    )
    if out_r is None or "patch_ref_single_norm" not in out_r:
        return None

    out_v = run_noisy_trial_with_ref_patches(
        snr_db, param, constellation, multi_vel, seed, ref_center=ref_center
    )
    if out_v is None or "patch_ref_single_norm" not in out_v:
        return None

    s_norm = out_s["patch_self_norm"]
    ms = compute_structure_metrics(s_norm)

    n_norm_r = out_r["patch_ref_single_norm"]
    patch_diff_r = (n_norm_r.astype(np.float32) - s_norm.astype(np.float32))
    mn_r = compute_structure_metrics(n_norm_r)
    feat2_r = np.array(
        [
            mn_r["centroid_shift_range"] - ms["centroid_shift_range"],
            mn_r["lr_asym"] - ms["lr_asym"],
        ],
        dtype=np.float32,
    )
    rec_r = {
        "feat2": feat2_r,
        "patch_diff": patch_diff_r,
        "y": float(out_r["main_r_true"] - out_r["r_coarse"]),
        "r_true": float(out_r["main_r_true"]),
        "r_coarse": float(out_r["r_coarse"]),
        "r_quad": float(out_r["r_quad"]),
        "snr_db": float(snr_db),
        "seed": int(seed),
        "single_patch_norm": s_norm.astype(np.float32),
        "near_ref_patch_norm": n_norm_r.astype(np.float32),
    }

    n_norm_v = out_v["patch_ref_single_norm"]
    patch_diff_v = (n_norm_v.astype(np.float32) - s_norm.astype(np.float32))
    mn_v = compute_structure_metrics(n_norm_v)
    feat2_v = np.array(
        [
            mn_v["centroid_shift_doppler"] - ms["centroid_shift_doppler"],
            mn_v["ud_asym"] - ms["ud_asym"],
        ],
        dtype=np.float32,
    )
    rec_v = {
        "feat2": feat2_v,
        "patch_diff": patch_diff_v,
        "y": float(out_v["main_v_true"] - out_v["v_coarse"]),
        "v_true": float(out_v["main_v_true"]),
        "v_coarse": float(out_v["v_coarse"]),
        "v_quad": float(out_v["v_quad"]),
        "snr_db": float(snr_db),
        "seed": int(seed),
        "single_patch_norm": s_norm.astype(np.float32),
        "velocity_case_ref_patch_norm": n_norm_v.astype(np.float32),
    }

    return rec_r, rec_v


def build_snr_schedule(rng: np.random.RandomState) -> np.ndarray:
    sched = []
    for snr, c in SNR_COUNTS.items():
        sched.extend([snr] * c)
    sched = np.array(sched, dtype=np.float64)
    rng.shuffle(sched)
    return sched


def stratified_train_val_test(snr_db: np.ndarray, rng: np.random.RandomState) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_parts: List[np.ndarray] = []
    val_parts: List[np.ndarray] = []
    test_parts: List[np.ndarray] = []
    for snr in SNR_LEVELS:
        nt, nv, nte = STRATIFIED_SPLITS[snr]
        idx = np.where(snr_db == snr)[0]
        if len(idx) != nt + nv + nte:
            raise RuntimeError(
                f"Stratified split: expected {nt + nv + nte} samples at SNR={snr:g} dB, got {len(idx)}"
            )
        rng.shuffle(idx)
        train_parts.append(idx[:nt])
        val_parts.append(idx[nt : nt + nv])
        test_parts.append(idx[nt + nv :])
    train_idx = np.sort(np.concatenate(train_parts))
    val_idx = np.sort(np.concatenate(val_parts))
    test_idx = np.sort(np.concatenate(test_parts))
    return train_idx, val_idx, test_idx


def stack_and_save_range(rows: List[Dict], train_idx, val_idx, test_idx, path: str) -> None:
    n = len(rows)
    feat2 = np.stack([r["feat2"] for r in rows], axis=0)
    patch_diff = np.stack([r["patch_diff"] for r in rows], axis=0).astype(np.float32)
    y = np.array([r["y"] for r in rows], dtype=np.float32)
    r_true = np.array([r["r_true"] for r in rows], dtype=np.float64)
    r_coarse = np.array([r["r_coarse"] for r in rows], dtype=np.float64)
    r_quad = np.array([r["r_quad"] for r in rows], dtype=np.float64)
    snr_db = np.array([r["snr_db"] for r in rows], dtype=np.float64)
    seeds = np.array([r["seed"] for r in rows], dtype=np.int64)
    single_patch_norm = np.stack([r["single_patch_norm"] for r in rows], axis=0).astype(np.float32)
    near_ref_patch_norm = np.stack([r["near_ref_patch_norm"] for r in rows], axis=0).astype(np.float32)

    np.savez_compressed(
        path,
        feat2=feat2,
        patch_diff=patch_diff,
        y=y,
        r_true=r_true,
        r_coarse=r_coarse,
        r_quad=r_quad,
        snr_db=snr_db,
        seed=seeds,
        single_patch_norm=single_patch_norm,
        near_ref_patch_norm=near_ref_patch_norm,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        meta=np.array(
            [
                {
                    "random_seed": RANDOM_SEED,
                    "split_seed": RANDOM_SEED + 910001,
                    "num_samples": n,
                    "snr_levels": SNR_LEVELS,
                    "snr_counts": SNR_COUNTS,
                    "range_sep_r": RANGE_SEP_R,
                    "range_sep_v": RANGE_SEP_V,
                    "train_frac": TRAIN_FRAC,
                    "val_frac": VAL_FRAC,
                    "script": "build_joint_dataset_unresolved_range_velocity.py",
                    "task": "range_refinement",
                }
            ],
            dtype=object,
        ),
    )


def stack_and_save_velocity(rows: List[Dict], train_idx, val_idx, test_idx, path: str) -> None:
    n = len(rows)
    feat2 = np.stack([r["feat2"] for r in rows], axis=0)
    patch_diff = np.stack([r["patch_diff"] for r in rows], axis=0).astype(np.float32)
    y = np.array([r["y"] for r in rows], dtype=np.float32)
    v_true = np.array([r["v_true"] for r in rows], dtype=np.float64)
    v_coarse = np.array([r["v_coarse"] for r in rows], dtype=np.float64)
    v_quad = np.array([r["v_quad"] for r in rows], dtype=np.float64)
    snr_db = np.array([r["snr_db"] for r in rows], dtype=np.float64)
    seeds = np.array([r["seed"] for r in rows], dtype=np.int64)
    single_patch_norm = np.stack([r["single_patch_norm"] for r in rows], axis=0).astype(np.float32)
    velocity_case_ref_patch_norm = np.stack([r["velocity_case_ref_patch_norm"] for r in rows], axis=0).astype(
        np.float32
    )

    np.savez_compressed(
        path,
        feat2=feat2,
        patch_diff=patch_diff,
        y=y,
        v_true=v_true,
        v_coarse=v_coarse,
        v_quad=v_quad,
        snr_db=snr_db,
        seed=seeds,
        single_patch_norm=single_patch_norm,
        velocity_case_ref_patch_norm=velocity_case_ref_patch_norm,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        meta=np.array(
            [
                {
                    "random_seed": RANDOM_SEED,
                    "split_seed": RANDOM_SEED + 910001,
                    "num_samples": n,
                    "snr_levels": SNR_LEVELS,
                    "snr_counts": SNR_COUNTS,
                    "vel_sep_r": VEL_SEP_R,
                    "vel_sep_v": VEL_SEP_V,
                    "train_frac": TRAIN_FRAC,
                    "val_frac": VAL_FRAC,
                    "script": "build_joint_dataset_unresolved_range_velocity.py",
                    "task": "velocity_refinement",
                }
            ],
            dtype=object,
        ),
    )


def snr_histogram(snr_db: np.ndarray) -> Dict[float, int]:
    h: Dict[float, int] = {}
    for s in SNR_LEVELS:
        h[s] = int(np.sum(snr_db == s))
    return h


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )

    rng_master = np.random.RandomState(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    param = base.make_default_param()
    constellation = np.squeeze(base.qammod_gray(param.M_QAM))
    range_case = base.CaseConfig("near_range_unresolved_r", RANGE_SEP_R, RANGE_SEP_V)
    vel_case = base.CaseConfig("near_vel_unresolved_v", VEL_SEP_R, VEL_SEP_V)

    snr_schedule = build_snr_schedule(rng_master)

    logger.info(
        "Joint dataset build: N=%d, SNR schedule %s, range sep=(%.1f,%.1f), vel sep=(%.1f,%.1f), max_attempts=%d",
        NUM_SAMPLES,
        SNR_COUNTS,
        RANGE_SEP_R,
        RANGE_SEP_V,
        VEL_SEP_R,
        VEL_SEP_V,
        MAX_ATTEMPTS,
    )

    rows_r: List[Dict] = []
    rows_v: List[Dict] = []
    attempts = 0
    k = 0
    t_build0 = time.perf_counter()
    while k < NUM_SAMPLES and attempts < MAX_ATTEMPTS:
        attempts += 1
        snr_db = float(snr_schedule[k])
        seed = int(RANDOM_SEED + attempts)
        pair = try_generate_joint_sample(
            param,
            constellation,
            seed,
            snr_db,
            range_case,
            vel_case,
        )
        if pair is None:
            continue
        rec_r, rec_v = pair
        rows_r.append(rec_r)
        rows_v.append(rec_v)
        k += 1
        if LOG_EACH_ACCEPTED_SAMPLE:
            logger.info(
                "sample %d/%d ok: snr_db=%.0f seed=%d attempts_so_far=%d",
                k,
                NUM_SAMPLES,
                snr_db,
                seed,
                attempts,
            )
        if k == 1 or k % PROGRESS_EVERY == 0 or k == NUM_SAMPLES:
            elapsed = time.perf_counter() - t_build0
            remain = NUM_SAMPLES - k
            if k > 0 and remain > 0:
                eta_sec = (elapsed / k) * remain
            else:
                eta_sec = 0.0
            logger.info(
                "Progress: %d/%d joint samples (attempts=%d, accept_rate=%.4f) | "
                "elapsed %s, ETA ~%s (%.2f samples/min)",
                k,
                NUM_SAMPLES,
                attempts,
                k / attempts if attempts else 0.0,
                _fmt_duration(elapsed),
                _fmt_duration(eta_sec) if remain > 0 else "0s",
                (k / elapsed) * 60.0 if elapsed > 0 else 0.0,
            )

    build_elapsed = time.perf_counter() - t_build0
    if k < NUM_SAMPLES:
        logger.warning(
            "Stopped at %d/%d joint samples after %d attempts (max_attempts=%d), elapsed %s.",
            k,
            NUM_SAMPLES,
            attempts,
            MAX_ATTEMPTS,
            _fmt_duration(build_elapsed),
        )

    if k < 50:
        raise RuntimeError(f"Too few samples: {k}. Increase MAX_ATTEMPTS or relax filters.")

    snr_r = np.array([r["snr_db"] for r in rows_r], dtype=np.float64)
    split_rng = np.random.RandomState(RANDOM_SEED + 910001)
    train_idx, val_idx, test_idx = stratified_train_val_test(snr_r, split_rng)

    abs_range = os.path.abspath(OUTPUT_RANGE_NPZ)
    abs_vel = os.path.abspath(OUTPUT_VELOCITY_NPZ)
    stack_and_save_range(rows_r, train_idx, val_idx, test_idx, OUTPUT_RANGE_NPZ)
    stack_and_save_velocity(rows_v, train_idx, val_idx, test_idx, OUTPUT_VELOCITY_NPZ)

    hr = snr_histogram(snr_r)
    hv = snr_histogram(np.array([r["snr_db"] for r in rows_v], dtype=np.float64))

    logger.info("--- Summary ---")
    logger.info("Range dataset: %d samples -> %s", len(rows_r), abs_range)
    logger.info("Velocity dataset: %d samples -> %s", len(rows_v), abs_vel)
    logger.info("Range SNR counts (dB): %s", hr)
    logger.info("Velocity SNR counts (dB): %s", hv)
    logger.info("Train / val / test: %d / %d / %d", len(train_idx), len(val_idx), len(test_idx))
    logger.info("Build wall time: %s", _fmt_duration(build_elapsed))
    print()
    print("=== Joint dataset build complete ===")
    print(f"Range samples:     {len(rows_r)}  ->  {abs_range}")
    print(f"Velocity samples:  {len(rows_v)}  ->  {abs_vel}")
    print(f"SNR counts (range):     {hr}")
    print(f"SNR counts (velocity):  {hv}")
    print(f"train / val / test:  {len(train_idx)} / {len(val_idx)} / {len(test_idx)}")
    print(f"build wall time:  {_fmt_duration(build_elapsed)}")
    print(f"Split: stratified 70/15/15 per SNR bucket (split_seed={RANDOM_SEED + 910001})")


if __name__ == "__main__":
    main()
