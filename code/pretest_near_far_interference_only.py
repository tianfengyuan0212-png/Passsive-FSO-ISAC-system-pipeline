"""
pretest_near_far_interference_range_quadratic.py

Step 2 pre-test:
Compare coarse vs. quadratic range error of the main target under near-vs-far
interference, and check whether quadratic gain drops in paired samples.

Excludes:
- ML training / inference
"""

from __future__ import annotations

import os
import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

import final_simu_ISAC_V4 as simu
from rv_refine_data_v2 import sample_single_target_param


# ==== Reuse same components as deltaR_sweep ====
AttrDict = simu.AttrDict
qammod_gray = simu.qammod_gray
channel_matrix = simu.channel_matrix
estimate_channel = simu.estimate_channel
estimate_channel_with_pilots_pointwise = simu.estimate_channel_with_pilots_pointwise
compute_2d_range_doppler_spectrum = simu.compute_2d_range_doppler_spectrum
os_cfar_2d = simu.os_cfar_2d
extract_targets_from_cfar_new = simu.extract_targets_from_cfar_new
refine_targets_on_highres_rdm = simu.refine_targets_on_highres_rdm


# =============================================================================
# Parameters
# =============================================================================
RANDOM_SEED = 42
NUM_SAMPLES = 200
SNR_DB = 12.0

# Main target fixed parameters (physical quantities)
# Note: This version uses random per-sample main target sampling
# (see pretest_multitarget_separation.py). MAIN_* values are kept as
# fallback defaults and are not used in the primary flow.
MAIN_R_M = 36.0
MAIN_V_MPS = 0.50
MAIN_THETA_DEG = 20.0

# Interference target fixed angle (amplitude comes from geometry and channel)
INTERF_THETA_DEG = 20.0
THETA_TX_DEG = 40.0
THETA_RX_DEG = 40.0
V_RANGE = (0.5, 1.4)

# near / far separation (in units of DeltaR / DeltaV)
# sep_v=0: interference has the same velocity as main target;
# non-zero: adds |sep_v|*DeltaV separation in velocity (sign matches range direction)
FAR_SEP_R = 20.0
FAR_SEP_V = 7.0
NEAR_SEP_R = 1.0
NEAR_SEP_V = 1.0

PATCH_SIZE = 64
SCALE_D = 10
SCALE_R = 10

# Main target association tolerance (for selecting main target from multiple detections)
ASSOC_TOL_R = 2.0   # in DeltaR
ASSOC_TOL_V = 2.0   # in DeltaV

SAVE_FIG = True
OUTPUT_PREFIX = "near_far"


@dataclass
class CaseConfig:
    name: str
    sep_r: float  # in DeltaR
    sep_v: float  # in DeltaV


def copy_attrdict(original):
    new_dict = AttrDict()
    for key, value in original.items():
        if isinstance(value, (list, tuple)):
            new_dict[key] = type(value)(value)
        elif isinstance(value, dict):
            new_dict[key] = copy_attrdict(value) if isinstance(value, AttrDict) else dict(value)
        else:
            new_dict[key] = value
    return new_dict


def make_default_param() -> AttrDict:
    # Keep same calibration as deltaR_sweep.py
    param = AttrDict()
    param.batch_size = 128
    param.Nt = 1
    param.Nr = 1
    param.M = 256
    param.N = 800
    param.wp = 16
    param.M_QAM = 4
    param.w = int(np.log2(param.M_QAM))
    param.c = 3e8
    param.wavelength = 1550e-9
    param.fc = param.c / param.wavelength
    param.delta_f = 1.25e6
    param.T = 1 / param.delta_f
    param.B = param.delta_f * param.N
    param.da = param.wavelength / 2
    param.eta = 1
    param.theta = 3 * np.pi / 180
    param.theta_before = 0.25e-3
    param.Arx = 0.001
    param.M_I = 256
    param.N_I = 8000
    param.num_pilot_symbols = param.M // param.wp
    param.M_I_pilot = param.num_pilot_symbols * 10
    param.Is_coupler = True
    param.Is_single_target = False
    param.Distance = 30
    param.threshold = 3.5e-8
    param.dr = 70
    param.Np = 12500
    param.g = 50
    return param


def compute_delta_r_v(param) -> Tuple[float, float]:
    delta_r = param.c / (param.N * param.delta_f)
    delta_v = param.c / (param.T * param.num_pilot_symbols * param.fc)
    return delta_r, delta_v


def get_valid_range(param) -> Tuple[float, float]:
    r_min = param.Distance + 0.01
    r_max = (param.N_I - 1) * param.c / (param.N_I * param.delta_f)
    return r_min, r_max


def get_valid_velocity(param) -> Tuple[float, float]:
    # Consistent with deltaV_sweep, accounting for CFAR edge regions
    train_d = 8
    guard_d = 3
    half_d = train_d + guard_d
    nd = param.M_I_pilot
    v_idx_min = half_d
    v_idx_max = nd - half_d - 1
    v_min = v_idx_min * param.c / (param.T * param.M_I_pilot * param.fc)
    v_max = v_idx_max * param.c / (param.T * param.M_I_pilot * param.fc)
    return v_min, v_max


def build_two_target_case(case: CaseConfig, param) -> Tuple[List[Tuple[float, float, float]], Dict[str, float]]:
    delta_r, delta_v = compute_delta_r_v(param)
    dr_m = case.sep_r * delta_r
    dv_mps = case.sep_v * delta_v

    theta_main = MAIN_THETA_DEG * np.pi / 180.0
    theta_interf = INTERF_THETA_DEG * np.pi / 180.0

    main = (float(MAIN_R_M), float(MAIN_V_MPS), float(theta_main))
    # sep_v=0 -> v_interf = v_main; otherwise same direction as range: +r side is v_main+dv
    interf = (float(MAIN_R_M + dr_m), float(MAIN_V_MPS + dv_mps), float(theta_interf))

    r_min, r_max = get_valid_range(param)
    v_min, v_max = get_valid_velocity(param)

    if not (r_min <= interf[0] <= r_max and v_min <= interf[1] <= v_max):
        # Try opposite direction, keeping separation
        interf = (float(MAIN_R_M - dr_m), float(MAIN_V_MPS - dv_mps), float(theta_interf))
    if not (r_min <= interf[0] <= r_max and v_min <= interf[1] <= v_max):
        raise ValueError(f"{case.name}: interference target out of valid range in both directions")

    multi_target = [(param.Distance, 0.0, 0.0), main, interf]
    meta = {
        "main_r_true": main[0],
        "main_v_true": main[1],
        "interf_r_true": interf[0],
        "interf_v_true": interf[1],
        "dr_m": dr_m,
        "dv_mps": abs(float(dv_mps)),
    }
    return multi_target, meta


def build_two_target_case_from_main(
    case: CaseConfig,
    param,
    main_r_m: float,
    main_v_mps: float,
    main_theta_rad: float,
    dir_r: int,
) -> Tuple[List[Tuple[float, float, float]], Dict[str, float]]:
    """
    Build a near/far case from a given main target (for paired random sampling).
    """
    delta_r, delta_v = compute_delta_r_v(param)
    dr_m = case.sep_r * delta_r
    dv_mps = case.sep_v * delta_v
    theta_interf = INTERF_THETA_DEG * np.pi / 180.0

    main = (float(main_r_m), float(main_v_mps), float(main_theta_rad))
    interf = (
        float(main_r_m + dir_r * dr_m),
        float(main_v_mps + dir_r * dv_mps),
        float(theta_interf),
    )
    multi_target = [(param.Distance, 0.0, 0.0), main, interf]
    meta = {
        "main_r_true": main[0],
        "main_v_true": main[1],
        "interf_r_true": interf[0],
        "interf_v_true": interf[1],
        "dr_m": abs(dr_m),
        "dv_mps": abs(float(dv_mps)),
    }
    return multi_target, meta


def case_target_valid(multi_target: List[Tuple[float, float, float]], param) -> bool:
    r_min, r_max = get_valid_range(param)
    v_min, v_max = get_valid_velocity(param)
    for i in range(1, len(multi_target)):
        r, v, _ = multi_target[i]
        if r < r_min or r > r_max or v < v_min or v > v_max:
            return False
    return True


def crop_patch_around_peak(spectrum_2d, v_idx, r_idx, patch_size=64):
    nd, nr = spectrum_2d.shape
    half = patch_size // 2
    v_min = max(0, v_idx - half)
    v_max = min(nd, v_idx + half)
    r_min = max(0, r_idx - half)
    r_max = min(nr, r_idx + half)
    patch = spectrum_2d[v_min:v_max, r_min:r_max].copy()

    pad_v_before = max(0, half - (v_idx - v_min))
    pad_v_after = max(0, half - (v_max - v_idx - 1))
    pad_r_before = max(0, half - (r_idx - r_min))
    pad_r_after = max(0, half - (r_max - r_idx - 1))
    if pad_v_before > 0 or pad_v_after > 0 or pad_r_before > 0 or pad_r_after > 0:
        patch = np.pad(
            patch,
            ((pad_v_before, pad_v_after), (pad_r_before, pad_r_after)),
            mode="constant",
            constant_values=0.0,
        )
    if patch.shape != (patch_size, patch_size):
        out = np.zeros((patch_size, patch_size), dtype=patch.dtype)
        h = min(patch_size, patch.shape[0])
        w = min(patch_size, patch.shape[1])
        out[:h, :w] = patch[:h, :w]
        patch = out
    return patch.astype(np.float32)


def quadratic_fit_refine(
    spectrum_2d: np.ndarray,
    v_peak_idx: int,
    r_peak_idx: int,
    window_size: int = 3,
) -> Tuple[float, float]:
    """
    Quadratic fitting for sub-bin refinement, aligned with evaluate_rv_refine_v3.py.
    Returns (r_refined_idx, v_refined_idx) as continuous-valued indices.
    """
    nd, nr = spectrum_2d.shape
    v_peak_idx = int(np.clip(v_peak_idx, 0, nd - 1))
    r_peak_idx = int(np.clip(r_peak_idx, 0, nr - 1))

    r_start = max(0, r_peak_idx - window_size)
    r_end = min(nr, r_peak_idx + window_size + 1)
    r_indices = np.arange(r_start, r_end)
    r_values = spectrum_2d[v_peak_idx, r_indices]
    if len(r_indices) < 3 or np.sum(r_values) == 0:
        r_refined_idx = float(r_peak_idx)
    else:
        try:
            coeffs_r = np.polyfit(r_indices - r_peak_idx, r_values, deg=2)
            if abs(coeffs_r[0]) > 0:
                r_offset = -coeffs_r[1] / (2 * coeffs_r[0])
                r_refined_idx = float(np.clip(r_peak_idx + r_offset, r_start, r_end - 1))
            else:
                r_refined_idx = float(r_peak_idx)
        except Exception:
            r_refined_idx = float(r_peak_idx)

    v_start = max(0, v_peak_idx - window_size)
    v_end = min(nd, v_peak_idx + window_size + 1)
    v_indices = np.arange(v_start, v_end)
    v_values = spectrum_2d[v_indices, r_peak_idx]
    if len(v_indices) < 3 or np.sum(v_values) == 0:
        v_refined_idx = float(v_peak_idx)
    else:
        try:
            coeffs_v = np.polyfit(v_indices - v_peak_idx, v_values, deg=2)
            if abs(coeffs_v[0]) > 0:
                v_offset = -coeffs_v[1] / (2 * coeffs_v[0])
                v_refined_idx = float(np.clip(v_peak_idx + v_offset, v_start, v_end - 1))
            else:
                v_refined_idx = float(v_peak_idx)
        except Exception:
            v_refined_idx = float(v_peak_idx)
    return r_refined_idx, v_refined_idx


def run_single_trial_coarse(
    snr_db: float,
    param,
    constellation: np.ndarray,
    multi_target: List[Tuple[float, float, float]],
    seed: int,
) -> Optional[Dict]:
    local = copy_attrdict(param)
    local.Is_single_target = False
    local.multi_target = multi_target

    np.random.seed(seed)
    num_pilot_symbols = local.num_pilot_symbols
    data_indices_data = np.random.randint(0, local.M_QAM, size=(1, local.M, local.N))
    data_indices = np.repeat(data_indices_data, local.Nt, axis=0)
    x = constellation[data_indices]

    h_sum, h_all = channel_matrix(local, seed=seed)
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

    h_pilot_los = estimate_channel(yp, xp, local)
    h_nlos = h_pilot_los - h_all[0, :, :, :num_pilot_symbols, :]
    yp_nlos = np.zeros((local.Nr, num_pilot_symbols, local.N), dtype=np.complex128)
    for m in range(num_pilot_symbols):
        for n in range(local.N):
            yp_nlos[:, m, n] = h_nlos[:, :, m, n] @ xp[:, m, n]

    g_nlos = estimate_channel_with_pilots_pointwise(xp, yp_nlos)

    h_rv_nlos = compute_2d_range_doppler_spectrum(g_nlos, local.N_I, local.M_I_pilot)
    spectrum_2d = np.sum(np.abs(h_rv_nlos) ** 2, axis=(0, 1))
    det_mask, _, _ = os_cfar_2d(
        spectrum_2d,
        guard_d=6,
        guard_r=8,
        train_d=8,
        train_r=16,
        alpha=8,
        k_frac=0.75,
    )
    targets_coarse = extract_targets_from_cfar_new(
        det_mask,
        spectrum_2d,
        min_area=40,
        max_targets=None,
        use_energy_filter=True,
        energy_quantile=0.95,
        energy_factor=3,
    )

    h_rv_nlos_high = compute_2d_range_doppler_spectrum(
        g_nlos,
        local.N_I * SCALE_R,
        local.M_I_pilot * SCALE_D,
    )
    spectrum_2d_high = np.sum(np.abs(h_rv_nlos_high) ** 2, axis=(0, 1))
    refined_targets = refine_targets_on_highres_rdm(
        targets_coarse,
        spectrum_2d_high,
        scale_d=SCALE_D,
        scale_r=SCALE_R,
        margin_d=15,
        margin_r=15,
    )
    if len(refined_targets) == 0:
        return None

    main_r_true, main_v_true = multi_target[1][0], multi_target[1][1]
    delta_r, delta_v = compute_delta_r_v(local)
    best_idx = None
    best_score = np.inf
    for i, tgt in enumerate(refined_targets):
        r_idx = tgt["range_idx_hi"]
        v_idx = tgt["doppler_idx_hi"]
        r_est = r_idx * local.c / (local.N_I * SCALE_R * local.delta_f)
        v_est = v_idx * local.c / (local.T * local.M_I_pilot * SCALE_D * local.fc)
        score = abs(r_est - main_r_true) / (delta_r + 1e-12) + abs(v_est - main_v_true) / (delta_v + 1e-12)
        if score < best_score:
            best_score = score
            best_idx = i

    if best_idx is None:
        return None

    tgt_main = refined_targets[best_idx]
    r_idx_main = int(tgt_main["range_idx_hi"])
    v_idx_main = int(tgt_main["doppler_idx_hi"])
    r_est_main = r_idx_main * local.c / (local.N_I * SCALE_R * local.delta_f)
    v_est_main = v_idx_main * local.c / (local.T * local.M_I_pilot * SCALE_D * local.fc)

    err_r = abs(r_est_main - main_r_true)
    err_v = abs(v_est_main - main_v_true)
    err_r_delta = err_r / (delta_r + 1e-12)
    err_v_delta = err_v / (delta_v + 1e-12)

    if err_r_delta > ASSOC_TOL_R * 4 or err_v_delta > ASSOC_TOL_V * 4:
        return None

    patch = crop_patch_around_peak(spectrum_2d_high, v_idx_main, r_idx_main, patch_size=PATCH_SIZE)

    # Quadratic refinement (used only for range error comparison)
    r_quad_idx, v_quad_idx = quadratic_fit_refine(
        spectrum_2d_high,
        v_idx_main,
        r_idx_main,
        window_size=3,
    )
    r_quad_est = r_quad_idx * local.c / (local.N_I * SCALE_R * local.delta_f)
    err_r_quad = abs(r_quad_est - main_r_true)
    err_r_quad_delta = err_r_quad / (delta_r + 1e-12)

    return {
        "err_r_m": float(err_r),
        "err_v_mps": float(err_v),
        "err_r_delta": float(err_r_delta),
        "err_v_delta": float(err_v_delta),
        "err_r_quad_m": float(err_r_quad),
        "err_r_quad_delta": float(err_r_quad_delta),
        "patch": patch,
    }


def run_case_batch(case: CaseConfig, param, constellation, seeds: Optional[List[int]] = None) -> Dict[str, np.ndarray]:
    patches = []
    err_r_m = []
    err_r_delta = []
    err_r_quad_m = []
    err_r_quad_delta = []

    multi_target, meta = build_two_target_case(case, param)
    print(
        f"[{case.name}] main=({meta['main_r_true']:.3f}m,{meta['main_v_true']:.3f}m/s), "
        f"interf=({meta['interf_r_true']:.3f}m,{meta['interf_v_true']:.3f}m/s), "
        f"dr={meta['dr_m']:.6f}m, dv={meta['dv_mps']:.6f}m/s"
    )

    attempts = 0
    if seeds is None:
        max_attempts = NUM_SAMPLES * 10
        seed_iter = None
    else:
        max_attempts = len(seeds)
        seed_iter = iter(seeds)
    while len(patches) < NUM_SAMPLES and attempts < max_attempts:
        attempts += 1
        if seed_iter is None:
            seed = RANDOM_SEED + attempts
        else:
            seed = next(seed_iter)
        out = run_single_trial_coarse(SNR_DB, param, constellation, multi_target, seed=seed)
        if out is None:
            continue
        patches.append(out["patch"])
        err_r_m.append(out["err_r_m"])
        err_r_delta.append(out["err_r_delta"])
        err_r_quad_m.append(out["err_r_quad_m"])
        err_r_quad_delta.append(out["err_r_quad_delta"])
        if len(patches) % 20 == 0 or len(patches) == NUM_SAMPLES:
            print(f"  {case.name}: accepted {len(patches)}/{NUM_SAMPLES} (attempts={attempts})")

    if len(patches) == 0:
        raise RuntimeError(f"{case.name}: no valid samples collected.")

    if len(patches) < NUM_SAMPLES:
        print(f"[WARN] {case.name}: only {len(patches)}/{NUM_SAMPLES} valid samples.")

    return {
        "patches": np.stack(patches, axis=0).astype(np.float32),
        "err_r_m": np.array(err_r_m, dtype=np.float64),
        "err_r_delta": np.array(err_r_delta, dtype=np.float64),
        "err_r_quad_m": np.array(err_r_quad_m, dtype=np.float64),
        "err_r_quad_delta": np.array(err_r_quad_delta, dtype=np.float64),
        "accepted": np.array([len(patches)], dtype=np.int32),
        "attempts": np.array([attempts], dtype=np.int32),
    }


def run_paired_batches(far_case: CaseConfig, near_case: CaseConfig, param, constellation):
    """
    Paired mode: far/near samples for each pair share the same seed.
    Only when both succeed is a valid pair recorded.
    """
    print("[paired sampling] main target is randomly sampled per pair; far/near share the same seed.")

    far_patches, near_patches = [], []
    far_err_r_m, near_err_r_m = [], []
    far_err_r_delta, near_err_r_delta = [], []
    far_err_r_quad_m, near_err_r_quad_m = [], []
    far_err_r_quad_delta, near_err_r_quad_delta = [], []
    far_gain_r_m, near_gain_r_m = [], []
    gain_drop_r_m = []
    paired_seeds = []
    far_main_r_m, near_main_r_m = [], []
    far_main_v_mps, near_main_v_mps = [], []

    attempts = 0
    max_attempts = NUM_SAMPLES * 20
    while len(paired_seeds) < NUM_SAMPLES and attempts < max_attempts:
        attempts += 1
        seed = RANDOM_SEED + attempts
        np.random.seed(seed)
        main_r, main_v, main_theta, _ = sample_single_target_param(
            param,
            theta_tx_deg=THETA_TX_DEG,
            theta_rx_deg=THETA_RX_DEG,
            v_range=V_RANGE,
        )

        # Boundary protection: first try a random direction; if far/near is out of range,
        # try the opposite direction.
        dir_pref = int(np.random.choice([-1, 1]))
        candidate_dirs = [dir_pref, -dir_pref]
        far_target = None
        near_target = None
        far_meta = None
        near_meta = None
        for dir_r in candidate_dirs:
            ft, fm = build_two_target_case_from_main(far_case, param, main_r, main_v, main_theta, dir_r=dir_r)
            nt, nm = build_two_target_case_from_main(near_case, param, main_r, main_v, main_theta, dir_r=dir_r)
            if case_target_valid(ft, param) and case_target_valid(nt, param):
                far_target, near_target = ft, nt
                far_meta, near_meta = fm, nm
                break
        if far_target is None or near_target is None:
            continue

        out_far = run_single_trial_coarse(SNR_DB, param, constellation, far_target, seed=seed)
        out_near = run_single_trial_coarse(SNR_DB, param, constellation, near_target, seed=seed)
        if out_far is None or out_near is None:
            continue

        paired_seeds.append(seed)
        far_patches.append(out_far["patch"])
        near_patches.append(out_near["patch"])
        far_err_r_m.append(out_far["err_r_m"])
        near_err_r_m.append(out_near["err_r_m"])
        far_err_r_delta.append(out_far["err_r_delta"])
        near_err_r_delta.append(out_near["err_r_delta"])
        far_err_r_quad_m.append(out_far["err_r_quad_m"])
        near_err_r_quad_m.append(out_near["err_r_quad_m"])
        far_err_r_quad_delta.append(out_far["err_r_quad_delta"])
        near_err_r_quad_delta.append(out_near["err_r_quad_delta"])
        gain_far = out_far["err_r_m"] - out_far["err_r_quad_m"]
        gain_near = out_near["err_r_m"] - out_near["err_r_quad_m"]
        far_gain_r_m.append(gain_far)
        near_gain_r_m.append(gain_near)
        gain_drop_r_m.append(gain_near - gain_far)
        far_main_r_m.append(far_meta["main_r_true"])
        near_main_r_m.append(near_meta["main_r_true"])
        far_main_v_mps.append(far_meta["main_v_true"])
        near_main_v_mps.append(near_meta["main_v_true"])
        print(
            f"  [pair {len(paired_seeds):03d}] seed={seed} | "
            f"main=({far_meta['main_r_true']:.3f}m,{far_meta['main_v_true']:.3f}m/s) | "
            f"far_interf=({far_meta['interf_r_true']:.3f}m,{far_meta['interf_v_true']:.3f}m/s,dr={far_meta['dr_m']:.3f}m) | "
            f"near_interf=({near_meta['interf_r_true']:.3f}m,{near_meta['interf_v_true']:.3f}m/s,dr={near_meta['dr_m']:.3f}m)"
        )

        if len(paired_seeds) % 20 == 0 or len(paired_seeds) == NUM_SAMPLES:
            print(f"  paired accepted {len(paired_seeds)}/{NUM_SAMPLES} (attempts={attempts})")

    if len(paired_seeds) == 0:
        raise RuntimeError("No valid far/near paired samples collected.")
    if len(paired_seeds) < NUM_SAMPLES:
        print(f"[WARN] only {len(paired_seeds)}/{NUM_SAMPLES} paired samples collected.")

    far_res = {
        "patches": np.stack(far_patches, axis=0).astype(np.float32),
        "err_r_m": np.array(far_err_r_m, dtype=np.float64),
        "err_r_delta": np.array(far_err_r_delta, dtype=np.float64),
        "err_r_quad_m": np.array(far_err_r_quad_m, dtype=np.float64),
        "err_r_quad_delta": np.array(far_err_r_quad_delta, dtype=np.float64),
        "gain_r_m": np.array(far_gain_r_m, dtype=np.float64),
        "accepted": np.array([len(paired_seeds)], dtype=np.int32),
        "attempts": np.array([attempts], dtype=np.int32),
    }
    near_res = {
        "patches": np.stack(near_patches, axis=0).astype(np.float32),
        "err_r_m": np.array(near_err_r_m, dtype=np.float64),
        "err_r_delta": np.array(near_err_r_delta, dtype=np.float64),
        "err_r_quad_m": np.array(near_err_r_quad_m, dtype=np.float64),
        "err_r_quad_delta": np.array(near_err_r_quad_delta, dtype=np.float64),
        "gain_r_m": np.array(near_gain_r_m, dtype=np.float64),
        "accepted": np.array([len(paired_seeds)], dtype=np.int32),
        "attempts": np.array([attempts], dtype=np.int32),
    }
    paired_stats = {
        "far_gain_r_m": np.array(far_gain_r_m, dtype=np.float64),
        "near_gain_r_m": np.array(near_gain_r_m, dtype=np.float64),
        "gain_drop_r_m": np.array(gain_drop_r_m, dtype=np.float64),
        "paired_seeds": np.array(paired_seeds, dtype=np.int64),
        "far_main_r_m": np.array(far_main_r_m, dtype=np.float64),
        "near_main_r_m": np.array(near_main_r_m, dtype=np.float64),
        "far_main_v_mps": np.array(far_main_v_mps, dtype=np.float64),
        "near_main_v_mps": np.array(near_main_v_mps, dtype=np.float64),
    }
    return far_res, near_res, paired_stats


def summarize(case_result: Dict[str, np.ndarray]) -> Dict[str, float]:
    gain = case_result["gain_r_m"]
    return {
        "mae_r_coarse_m": float(np.mean(case_result["err_r_m"])),
        "mae_r_coarse_delta": float(np.mean(case_result["err_r_delta"])),
        "mae_r_quad_m": float(np.mean(case_result["err_r_quad_m"])),
        "mae_r_quad_delta": float(np.mean(case_result["err_r_quad_delta"])),
        "mean_gain_r_m": float(np.mean(gain)),
        "std_gain_r_m": float(np.std(gain)),
        "positive_gain_ratio": float(np.mean(gain > 0)),
    }


def mean_patch_and_slices(patches: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean_patch = np.mean(patches, axis=0)
    c = mean_patch.shape[0] // 2
    horizontal = mean_patch[c, :]
    vertical = mean_patch[:, c]
    return mean_patch, horizontal, vertical


def save_summary_txt(path: str, far_s: Dict[str, float], near_s: Dict[str, float], paired_cmp: Dict[str, float]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("Near-vs-Far Range Error Summary (Coarse vs Quadratic)\n")
        f.write("Goal: compare range error under near/far interference using coarse and quadratic refine.\n\n")
        f.write("[Far]\n")
        f.write(f"MAE range coarse: {far_s['mae_r_coarse_m']:.6f} m ({far_s['mae_r_coarse_delta']:.6f} DeltaR)\n")
        f.write(f"MAE range quadratic: {far_s['mae_r_quad_m']:.6f} m ({far_s['mae_r_quad_delta']:.6f} DeltaR)\n\n")
        f.write(f"Mean quadratic gain: {far_s['mean_gain_r_m']:.6f} m\n")
        f.write(f"Std quadratic gain: {far_s['std_gain_r_m']:.6f} m\n")
        f.write(f"Positive gain ratio: {far_s['positive_gain_ratio']:.4f}\n\n")
        f.write("[Near]\n")
        f.write(f"MAE range coarse: {near_s['mae_r_coarse_m']:.6f} m ({near_s['mae_r_coarse_delta']:.6f} DeltaR)\n")
        f.write(f"MAE range quadratic: {near_s['mae_r_quad_m']:.6f} m ({near_s['mae_r_quad_delta']:.6f} DeltaR)\n\n")
        f.write(f"Mean quadratic gain: {near_s['mean_gain_r_m']:.6f} m\n")
        f.write(f"Std quadratic gain: {near_s['std_gain_r_m']:.6f} m\n")
        f.write(f"Positive gain ratio: {near_s['positive_gain_ratio']:.4f}\n\n")
        f.write("[Near-Far]\n")
        f.write(f"Delta range MAE coarse: {near_s['mae_r_coarse_m'] - far_s['mae_r_coarse_m']:.6f} m\n")
        f.write(f"Delta range MAE quadratic: {near_s['mae_r_quad_m'] - far_s['mae_r_quad_m']:.6f} m\n")
        f.write("\n[Paired Comparison]\n")
        f.write(f"mean(gain_near - gain_far): {paired_cmp['mean_gain_drop_r_m']:.6f} m\n")
        f.write(f"ratio(gain_near < gain_far): {paired_cmp['ratio_gain_near_lt_far']:.4f}\n")
        f.write(f"ratio(gain_near <= 0): {paired_cmp['ratio_gain_near_le_zero']:.4f}\n")


def plot_compare(
    far_h: np.ndarray,
    near_h: np.ndarray,
    far_v: np.ndarray,
    near_v: np.ndarray,
    far_s: Dict[str, float],
    near_s: Dict[str, float],
    path: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(far_h, label="Far", linewidth=2)
    axes[0].plot(near_h, label="Near", linewidth=2)
    axes[0].set_title("Center Horizontal Slice (Range)")
    axes[0].set_xlabel("Range Bin in Patch")
    axes[0].set_ylabel("Intensity")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(far_v, label="Far", linewidth=2)
    axes[1].plot(near_v, label="Near", linewidth=2)
    axes[1].set_title("Center Vertical Slice (Velocity)")
    axes[1].set_xlabel("Velocity Bin in Patch")
    axes[1].set_ylabel("Intensity")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    labels = ["Far", "Near"]
    x = np.arange(2)
    w = 0.35
    axes[2].bar(x - w / 2, [far_s["mae_r_coarse_m"], near_s["mae_r_coarse_m"]], width=w, label="Coarse")
    axes[2].bar(x + w / 2, [far_s["mae_r_quad_m"], near_s["mae_r_quad_m"]], width=w, label="Quadratic")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_title("Range MAE: Far vs Near (Coarse / Quadratic)")
    axes[2].set_ylabel("MAE (m)")
    axes[2].grid(alpha=0.3, axis="y")
    axes[2].legend()

    fig.suptitle("Near-vs-Far Interference (Range Error + Slices)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_gain_compare(
    far_gain_r_m: np.ndarray,
    near_gain_r_m: np.ndarray,
    gain_drop_r_m: np.ndarray,
    path: str,
) -> None:
    """
    Gain statistics plot:
    - Left: Far/Near gain boxplot
    - Right: histogram of gain_near - gain_far with a vertical line at 0
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].boxplot(
        [far_gain_r_m, near_gain_r_m],
        labels=["Far", "Near"],
        showmeans=True,
        meanline=True,
    )
    axes[0].axhline(0.0, color="gray", linestyle="--", linewidth=1)
    axes[0].set_title("Quadratic Gain in Range (m)")
    axes[0].set_ylabel("gain = coarse_err - quad_err (m)")
    axes[0].grid(alpha=0.3, axis="y")

    axes[1].hist(gain_drop_r_m, bins=12, alpha=0.8, edgecolor="black")
    axes[1].axvline(0.0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_title("Histogram of gain_near - gain_far")
    axes[1].set_xlabel("gain_drop (m)")
    axes[1].set_ylabel("Count")
    axes[1].grid(alpha=0.3)

    fig.suptitle("Paired Gain Comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    np.random.seed(RANDOM_SEED)
    param = make_default_param()
    constellation = np.squeeze(qammod_gray(param.M_QAM))
    delta_r, delta_v = compute_delta_r_v(param)

    far_case = CaseConfig("far", FAR_SEP_R, FAR_SEP_V)
    near_case = CaseConfig("near", NEAR_SEP_R, NEAR_SEP_V)

    far_res, near_res, paired_stats = run_paired_batches(far_case, near_case, param, constellation)

    far_s = summarize(far_res)
    near_s = summarize(near_res)
    gain_far = paired_stats["far_gain_r_m"]
    gain_near = paired_stats["near_gain_r_m"]
    gain_drop = paired_stats["gain_drop_r_m"]
    paired_cmp = {
        "mean_gain_drop_r_m": float(np.mean(gain_drop)),
        "ratio_gain_near_lt_far": float(np.mean(gain_near < gain_far)),
        "ratio_gain_near_le_zero": float(np.mean(gain_near <= 0)),
    }

    far_patch, far_h, far_v = mean_patch_and_slices(far_res["patches"])
    near_patch, near_h, near_v = mean_patch_and_slices(near_res["patches"])

    print("\n=== Coarse Near-vs-Far Summary ===")
    print(f"SNR={SNR_DB}dB, batch={NUM_SAMPLES}, patch={PATCH_SIZE}, scale=({SCALE_D},{SCALE_R})")
    print(f"DeltaR={delta_r:.6f}m, DeltaV={delta_v:.6f}m/s")
    print(
        f"Far  sep=(dR={FAR_SEP_R}, dV={FAR_SEP_V}) -> "
        f"MAE_r_coarse={far_s['mae_r_coarse_m']:.6f}m, MAE_r_quad={far_s['mae_r_quad_m']:.6f}m"
    )
    print(
        f"Near sep=(dR={NEAR_SEP_R}, dV={NEAR_SEP_V}) -> "
        f"MAE_r_coarse={near_s['mae_r_coarse_m']:.6f}m, MAE_r_quad={near_s['mae_r_quad_m']:.6f}m"
    )
    print(
        f"Near-Far delta -> dMAE_r_coarse={near_s['mae_r_coarse_m'] - far_s['mae_r_coarse_m']:.6f}m, "
        f"dMAE_r_quad={near_s['mae_r_quad_m'] - far_s['mae_r_quad_m']:.6f}m"
    )
    print("\n[Gain Stats]")
    print(
        f"Far  gain: mean={far_s['mean_gain_r_m']:.6f}m, std={far_s['std_gain_r_m']:.6f}m, "
        f"positive_ratio={far_s['positive_gain_ratio']:.3f}"
    )
    print(
        f"Near gain: mean={near_s['mean_gain_r_m']:.6f}m, std={near_s['std_gain_r_m']:.6f}m, "
        f"positive_ratio={near_s['positive_gain_ratio']:.3f}"
    )
    print(
        f"Paired: mean(gain_near-gain_far)={paired_cmp['mean_gain_drop_r_m']:.6f}m, "
        f"ratio(gain_near<gain_far)={paired_cmp['ratio_gain_near_lt_far']:.3f}, "
        f"ratio(gain_near<=0)={paired_cmp['ratio_gain_near_le_zero']:.3f}"
    )

    npz_path = f"{OUTPUT_PREFIX}_results.npz"
    np.savez_compressed(
        npz_path,
        far_patches=far_res["patches"],
        near_patches=near_res["patches"],
        far_err_r_m=far_res["err_r_m"],
        far_err_r_quad_m=far_res["err_r_quad_m"],
        near_err_r_m=near_res["err_r_m"],
        near_err_r_quad_m=near_res["err_r_quad_m"],
        far_mean_patch=far_patch,
        near_mean_patch=near_patch,
        far_center_horizontal=far_h,
        near_center_horizontal=near_h,
        far_center_vertical=far_v,
        near_center_vertical=near_v,
        far_gain_r_m=paired_stats["far_gain_r_m"],
        near_gain_r_m=paired_stats["near_gain_r_m"],
        gain_drop_r_m=paired_stats["gain_drop_r_m"],
        paired_seeds=paired_stats["paired_seeds"],
        far_main_r_m=paired_stats["far_main_r_m"],
        near_main_r_m=paired_stats["near_main_r_m"],
        far_main_v_mps=paired_stats["far_main_v_mps"],
        near_main_v_mps=paired_stats["near_main_v_mps"],
        meta=np.array(
            [
                {
                    "random_seed": RANDOM_SEED,
                    "num_samples": NUM_SAMPLES,
                    "snr_db": SNR_DB,
                    "main_r_m": MAIN_R_M,
                    "main_v_mps": MAIN_V_MPS,
                    "far_sep_r": FAR_SEP_R,
                    "far_sep_v": FAR_SEP_V,
                    "near_sep_r": NEAR_SEP_R,
                    "near_sep_v": NEAR_SEP_V,
                    "patch_size": PATCH_SIZE,
                    "scale_d": SCALE_D,
                    "scale_r": SCALE_R,
                }
            ],
            dtype=object,
        ),
    )
    txt_path = f"{OUTPUT_PREFIX}_summary.txt"
    save_summary_txt(txt_path, far_s, near_s, paired_cmp)

    if SAVE_FIG:
        fig_path = f"{OUTPUT_PREFIX}_patch_compare.png"
        plot_compare(far_h, near_h, far_v, near_v, far_s, near_s, fig_path)
        print(f"Saved figure: {os.path.abspath(fig_path)}")
        gain_fig_path = f"{OUTPUT_PREFIX}_gain_compare.png"
        plot_gain_compare(
            paired_stats["far_gain_r_m"],
            paired_stats["near_gain_r_m"],
            paired_stats["gain_drop_r_m"],
            gain_fig_path,
        )
        print(f"Saved gain figure: {os.path.abspath(gain_fig_path)}")
    print(f"Saved npz: {os.path.abspath(npz_path)}")
    print(f"Saved txt: {os.path.abspath(txt_path)}")


if __name__ == "__main__":
    main()
