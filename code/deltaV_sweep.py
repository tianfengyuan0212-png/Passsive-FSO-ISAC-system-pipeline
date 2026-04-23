"""
Velocity resolution sweep: Pd vs (Δv/ΔV).
Two targets with fixed ranges r1=35 m, r2=37 m; sweep velocity separation Δv = ratio * ΔV.
Pipeline consistent with final_simu_ISAC_V3.py; matching tolerances fixed at range_tolerance=ΔR, velocity_tolerance=ΔV.
"""

import numpy as np
import time
import copy

# Import pipeline components from final_simu_ISAC_V4 (without executing its __main__)
import final_simu_ISAC_V4 as simu

AttrDict = simu.AttrDict
os_cfar_2d = simu.os_cfar_2d
extract_targets_from_cfar_new = simu.extract_targets_from_cfar_new
refine_targets_on_highres_rdm = simu.refine_targets_on_highres_rdm
qammod_gray = simu.qammod_gray
compute_2d_range_doppler_spectrum = simu.compute_2d_range_doppler_spectrum
estimate_channel = simu.estimate_channel
estimate_channel_with_pilots_pointwise = simu.estimate_channel_with_pilots_pointwise
estimate_channel_pilot_only_data = simu.estimate_channel_pilot_only_data
channel_matrix = simu.channel_matrix
channel_matrix_data = simu.channel_matrix_data
channel_recover = simu.channel_recover
solve_triangle = simu.solve_triangle
match_detections_to_truth = simu.match_detections_to_truth
compute_cell_level_far = simu.compute_cell_level_far
compute_avg_nmse = simu.compute_avg_nmse
compute_avg_mae = simu.compute_avg_mae
compute_avg_mse = simu.compute_avg_mse
compute_error_counts = simu.compute_error_counts
ml_detector = simu.ml_detector
import BSBL


def copy_attrdict(original):
    """Correctly copy an AttrDict object (consistent with rv_refine_data_v2 logic)."""
    new_dict = AttrDict()
    for key, value in original.items():
        if isinstance(value, (list, tuple)):
            new_dict[key] = type(value)(value)
        elif isinstance(value, dict):
            new_dict[key] = copy_attrdict(value) if isinstance(value, AttrDict) else dict(value)
        else:
            new_dict[key] = value
    return new_dict


def compute_DeltaR_DeltaV(param):
    """
    Theoretical range resolution ΔR = c/B, B = N*Δf;
    Velocity resolution ΔV consistent with final_simu_ISAC_V3: RDM index v_idx maps to
    v = v_idx * c / (T * M_I_pilot * fc), so one bin corresponds to ΔV = c / (T * M_I_pilot * fc).
    """
    B = param.N * param.delta_f
    DeltaR = param.c / B
    DeltaV = param.c / (param.T * param.num_pilot_symbols * param.fc)
    return DeltaR, DeltaV


def get_valid_range(param):
    """Valid range interval [r_min, r_max] (meters) for NLoS targets."""
    r_min = param.Distance + 0.01
    r_max = (param.N_I - 1) * param.c / (param.N_I * param.delta_f)
    return r_min, r_max


def get_valid_velocity(param):
    """
    Returns the valid velocity interval [v_min, v_max] (m/s) for NLoS targets,
    accounting for OS-CFAR edge discard (half_d = train_d + guard_d = 11).
    Consistent with deltaR_sweep.py logic to ensure targets are not in edge regions.
    """
    # OS-CFAR edge discard region (consistent with parameters in os_cfar_2d)
    train_d = 8
    guard_d = 3
    half_d = train_d + guard_d
    Nd = param.M_I_pilot  # velocity dimension length

    # Valid velocity index range: [half_d, Nd - half_d)
    v_idx_min = half_d
    v_idx_max = Nd - half_d - 1

    # Convert to physical velocity
    # v = v_idx * c / (T * M_I_pilot * fc)
    v_min = v_idx_min * param.c / (param.T * param.M_I_pilot * param.fc)
    v_max = v_idx_max * param.c / (param.T * param.M_I_pilot * param.fc)

    return v_min, v_max


def check_targets_valid(multi_target_list, param):
    """
    Check whether both r and v of each NLoS target in multi_target_list
    are within their valid ranges.
    Consistent with the "valid and in-range" philosophy of rv_refine_data_v2.
    """
    r_min, r_max = get_valid_range(param)
    v_min, v_max = get_valid_velocity(param)
    for i in range(1, len(multi_target_list)):
        r, v, theta = multi_target_list[i]
        if r < r_min or r > r_max:
            return False
        if v < v_min or v > v_max:
            return False
    return True


def build_targets_for_deltaV(ratio, param, r1, r2, v0, theta_deg=20.0):
    """
    Build a two-target list compatible with param.multi_target format,
    given normalized velocity separation ratio = Δv/ΔV.
    Can be passed directly to channel_matrix / param.multi_target.

    Inputs:
    - ratio: float, Δv/ΔV (sep_ratio)
    - param: AttrDict, must contain N, delta_f, c, T, M_I_pilot, fc, Distance, etc.
    - r1, r2: float, fixed ranges of the two targets (m), unchanged across sweep
    - v0: float, center velocity (m/s); v1 = v0 - Δv/2, v2 = v0 + Δv/2
    - theta_deg: float, shared transmit angle (degrees)

    Output:
    - multi_target: list of (r, v, theta)
        [LoS_path, target1, target2]
        target1 = (r1, v1, theta_rad), target2 = (r2, v2, theta_rad)
        Δv = ratio * ΔV, v1 = v0 - Δv/2, v2 = v0 + Δv/2

    Raises ValueError if r1/r2 or v1/v2 is outside the valid range.
    """
    DeltaR, DeltaV = compute_DeltaR_DeltaV(param)
    dv = ratio * DeltaV
    v1 = v0 - dv / 2.0
    v2 = v0 + dv / 2.0
    theta_rad = theta_deg * np.pi / 180.0

    r_min, r_max = get_valid_range(param)
    v_min, v_max = get_valid_velocity(param)

    if r1 < r_min or r1 > r_max:
        raise ValueError(
            f"build_targets_for_deltaV: r1={r1:.4f} out of valid range [{r_min:.4f}, {r_max:.4f}]"
        )
    if r2 < r_min or r2 > r_max:
        raise ValueError(
            f"build_targets_for_deltaV: r2={r2:.4f} out of valid range [{r_min:.4f}, {r_max:.4f}]"
        )
    if v1 < v_min or v1 > v_max:
        raise ValueError(
            f"build_targets_for_deltaV: v1={v1:.4f} out of valid range [{v_min:.4f}, {v_max:.4f}]"
        )
    if v2 < v_min or v2 > v_max:
        raise ValueError(
            f"build_targets_for_deltaV: v2={v2:.4f} out of valid range [{v_min:.4f}, {v_max:.4f}]"
        )
    if v1 >= v2:
        raise ValueError("build_targets_for_deltaV: v1 must be less than v2")

    LoS = (param.Distance, 0.0, 0.0)
    multi_target = [
        LoS,
        (float(r1), float(v1), theta_rad),
        (float(r2), float(v2), theta_rad),
    ]
    return multi_target


def run_one_trial_deltaV(
    SNR,
    param,
    constellation,
    channel_seed=None,
    noise_seed=None,
    range_tolerance=1.0,
    velocity_tolerance=0.2,
    verbose=False,
):
    """
    Single simulation trial consistent with final_simu_ISAC_V3.run_one_trial,
    with matching tolerances as parameters.
    param must already contain multi_target (set by build_targets_for_deltaV)
    and Is_single_target=False.
    Target parameters are fixed per MC: H and X are fixed when channel_seed is set;
    only noise_seed controls the noise.
    """
    num_pilot_symbols = param.num_pilot_symbols
    # Fix channel and transmit symbols: shared across all MCs for the same ratio;
    # otherwise use noise_seed to control the entire trial
    if channel_seed is not None:
        np.random.seed(channel_seed)
    elif noise_seed is not None:
        np.random.seed(noise_seed)
    data_indices_data = np.random.randint(
        0, param.M_QAM, size=(1, param.M, param.N)
    )
    data_indices = np.repeat(data_indices_data, param.Nt, axis=0)
    X = constellation[data_indices]

    H_sum, H_all = channel_matrix(param, seed=channel_seed if channel_seed is not None else 43)

    # Only noise varies across MCs (when channel_seed is already set)
    if channel_seed is not None and noise_seed is not None:
        np.random.seed(noise_seed)
    Y = np.zeros((param.Nr, param.M, param.N), dtype=np.complex128)
    for m in range(param.M):
        for n in range(param.N):
            Y[:, m, n] = H_sum[:, :, m, n] @ X[:, m, n]

    signal_power = np.mean(np.abs(Y) ** 2)
    noise_power = signal_power / (10 ** (SNR / 10))
    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(*Y.shape) + 1j * np.random.randn(*Y.shape)
    )
    Y_noisy = Y+noise

    Xp = X[:, :num_pilot_symbols, :]
    Xd = X[:, num_pilot_symbols:, :]
    Yp = Y_noisy[:, :num_pilot_symbols, :]
    Yd = Y_noisy[:, num_pilot_symbols:, :]

    H_pilot_los = estimate_channel(Yp, Xp, param)
    H_nlos = H_pilot_los - H_all[0, :, :, :num_pilot_symbols, :]
    Yp_nlos = np.zeros(
        (param.Nr, num_pilot_symbols, param.N), dtype=np.complex128
    )
    for m in range(num_pilot_symbols):
        for n in range(param.N):
            Yp_nlos[:, m, n] = H_nlos[:, :, m, n] @ Xp[:, m, n]

    G_NLOS = estimate_channel_with_pilots_pointwise(Xp, Yp_nlos)
    H_rv_NLOS = compute_2d_range_doppler_spectrum(
        G_NLOS, param.N_I, param.M_I_pilot
    )
    spectrum_2d = np.sum(np.abs(H_rv_NLOS) ** 2, axis=(0, 1))
    detected_targets = []
    det_mask, noise_est, threshold_map = os_cfar_2d(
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
    if verbose:
        print(f"    Detected {len(targets_coarse)} targets (connected bright blobs)")
    scale_d = 10
    scale_r = 10
    H_rv_NLOS_high = compute_2d_range_doppler_spectrum(G_NLOS, param.N_I * scale_r, param.M_I_pilot * scale_d)
    spectrum_2d_high = np.sum(np.abs(H_rv_NLOS_high) ** 2, axis=(0, 1))
    refined_targets = refine_targets_on_highres_rdm(
        targets_coarse,
        spectrum_2d_high,
        scale_d=scale_d,
        scale_r=scale_r,
        margin_d=15,
        margin_r=15,
    )
    for tgt in refined_targets:
        v_idx = tgt["doppler_idx_hi"]  # Doppler index (row)
        r_idx = tgt["range_idx_hi"]    # Range index (column)

        # Convert indices to physical quantities
        r = r_idx * param.c / (param.N_I * scale_r * param.delta_f)
        v = v_idx * param.c / (param.T * param.M_I_pilot * scale_d * param.fc)

        detected_targets.append((r, v))
    '''
    for tgt in targets_coarse:
        v_idx = tgt["doppler_idx"]
        r_idx = tgt["range_idx"]
        r = r_idx * param.c / (param.N_I * param.delta_f)
        v = v_idx * param.c / (param.T * param.M_I_pilot * param.fc)
        detected_targets.append((r, v))
    '''
    detected_targets = sorted(detected_targets, key=lambda x: x[0])

    target_list = param.multi_target
    real_targets = target_list[1:]
    r_true_list = [r for (r, v, theta) in real_targets]
    v_true_list = [v for (r, v, theta) in real_targets]
    r_list_est = [t[0] for t in detected_targets]
    v_list_est = [t[1] for t in detected_targets]

    Np = param.Np
    g = param.g
    W = np.zeros((param.N, param.Nt * Np), dtype=complex)
    Xp_bsbl = Xp[0, 0, :].reshape(param.Nt, param.N)
    for n_idx in range(param.N):
        cn = np.exp(
            -1j
            * 2
            * np.pi
            * n_idx
            * np.arange(1, Np + 1)
            / (g * param.N)
        )
        xn = Xp_bsbl[:, n_idx]
        W[n_idx, :] = np.kron(cn.T, xn.T)
    norms = np.zeros(param.Nt * Np)
    for i in range(param.Nt * Np):
        norms[i] = np.linalg.norm(W[:, i])
        if norms[i] > 0:
            W[:, i] /= norms[i]
    blkStartLoc = np.arange(0, param.Nt * Np, param.Nt)
    learnLambda = 1 if SNR <= 30 else 2
    tau_resolution = 1 / (g * param.B)
    tau1 = param.Distance / param.c
    tau_list = [tau1] + [r / param.c for (r, v) in detected_targets]
    idx_list = [
        int(np.clip(round(tau / tau_resolution) - 1, 0, Np - 1))
        for tau in tau_list
    ]
    priorNonZeroBlks = np.array(idx_list)
    Yp_bsbl = Yp[0, 0, :].reshape(param.N, param.Nr)
    result2 = BSBL.bsbl_fm_prior(
        W, Yp_bsbl, blkStartLoc, learnLambda,
        prior_non_zero_blks=priorNonZeroBlks,
    )
    for i in range(param.Nt * Np):
        result2["x"][i, :] = result2["x"][i, :] / norms[i]
    b_list = []
    b1 = np.sqrt(
        param.eta
        * param.Arx
        / (
            2
            * np.pi
            * (1 - np.cos(param.theta))
            * (param.Distance ** 2)
        )
    )
    b_list.append(b1)
    for (r, v), idx, tau in zip(detected_targets, idx_list[1:], tau_list[1:]):
        b_est = result2["x"][idx]
        b_list.append(abs(b_est))
    target_params_est = [(param.Distance, 0, b_list[0])]
    for (r, v), b in zip(detected_targets, b_list[1:]):
        target_params_est.append((r, v, b))
    H_sum_data_est, H_all_data_est = channel_recover(target_params_est, param)
    H_sum_data_true, H_all_data_true = channel_matrix_data(param)

    detection_rate, false_discovery_rate, num_tp, num_fp, num_fn, matched_pairs = match_detections_to_truth(
        detected_targets,
        real_targets,
        range_tolerance=range_tolerance,
        velocity_tolerance=velocity_tolerance,
    )
    if len(detected_targets) == 0:
        false_discovery_rate = np.nan
    far_cell = compute_cell_level_far(
        det_mask, real_targets, param,
        range_tolerance=range_tolerance,
        velocity_tolerance=velocity_tolerance,
    )
    all_detect = (detection_rate == 1.0) and (false_discovery_rate == 0.0)

    error_bits = np.nan
    total_bits = np.nan
    error_symbols = np.nan
    total_symbols = np.nan
    error_bits_pilot = np.nan
    error_symbols_pilot = np.nan
    error_bits_ideal = np.nan
    error_symbols_ideal = np.nan
    nmse_r = np.nan
    nmse_v = np.nan
    mae_r = np.nan
    mae_v = np.nan
    mse_r = np.nan
    mse_v = np.nan

    if all_detect:
        X_hat = ml_detector(Yd, H_sum_data_est, constellation)
        error_bits, total_bits, error_symbols, total_symbols = compute_error_counts(
            X_hat, Xd, constellation
        )
        H_pilot_only_data = estimate_channel_pilot_only_data(Yp, Xp, param)
        X_hat_pilot = ml_detector(Yd, H_pilot_only_data, constellation)
        error_bits_pilot, _, error_symbols_pilot, _ = compute_error_counts(
            X_hat_pilot, Xd, constellation
        )
        X_hat_ideal = ml_detector(Yd, H_sum_data_true, constellation)
        error_bits_ideal, _, error_symbols_ideal, _ = compute_error_counts(
            X_hat_ideal, Xd, constellation
        )
        if len(matched_pairs) > 0:
            r_true_matched = []
            r_est_matched = []
            v_true_matched = []
            v_est_matched = []
            for det_idx, true_idx, r_err, v_err in matched_pairs:
                r_true_matched.append(r_true_list[true_idx])
                v_true_matched.append(v_true_list[true_idx])
                r_est_matched.append(r_list_est[det_idx])
                v_est_matched.append(v_list_est[det_idx])
            nmse_r, nmse_v = compute_avg_nmse(
                r_true_matched, r_est_matched,
                v_true_matched, v_est_matched,
            )
            mae_r, mae_v = compute_avg_mae(
                r_true_matched, r_est_matched,
                v_true_matched, v_est_matched,
            )
            mse_r, mse_v = compute_avg_mse(
                r_true_matched, r_est_matched,
                v_true_matched, v_est_matched,
            )

    detection_success = all_detect
    false_alarm_occurred = num_fp > 0
    return (
        error_bits,
        total_bits,
        error_symbols,
        total_symbols,
        error_bits_pilot,
        error_symbols_pilot,
        error_bits_ideal,
        error_symbols_ideal,
        nmse_r,
        nmse_v,
        mae_r,
        mae_v,
        mse_r,
        mse_v,
        all_detect,
        detection_success,
        false_alarm_occurred,
        detection_rate,
        false_discovery_rate,
        far_cell,
        num_tp,
        num_fp,
        num_fn,
    )


def format_time(seconds):
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    else:
        return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60)}m {int(seconds % 60)}s"


if __name__ == "__main__":
    # System parameters consistent with final_simu_ISAC_V3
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
    param.theta = 40 * np.pi / 180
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

    constellation = np.squeeze(qammod_gray(param.M_QAM))
    DeltaR, DeltaV = compute_DeltaR_DeltaV(param)
    print(f"DeltaR = {DeltaR:.6f} m, DeltaV = {DeltaV:.6f} m/s")

    # (A) Two-target setup: fixed ranges, sweep Δv/ΔV
    r1, r2 = 35.0, 35.0  # m, fixed across sweep
    # Compute valid velocity range (accounting for OS-CFAR edge discard), use midpoint as v0
    v_min, v_max = get_valid_velocity(param)
    v0 = 1.0  # m/s, center velocity (ensures v1 and v2 are both in valid range)
    print(f"Valid velocity range: [{v_min:.6f}, {v_max:.6f}] m/s, v0 = {v0:.6f} m/s")
    sep_ratio_list = [0.75, 1.0, 2.0, 3.0, 4.0, 5.0]
    sep_ratio_list2 = [1.0]
    sep_v_list_mps = [ratio * DeltaV for ratio in sep_ratio_list]

    # (B) Simulation settings
    SNR_list = np.array([0])
    SNR_list2 = np.array([0, 4, 8, 12, 14, 16, 18, 20])
    num_mc = 50
    range_tolerance = DeltaR
    velocity_tolerance = DeltaV

    n_snr = len(SNR_list)
    n_ratio = len(sep_ratio_list)
    total_error_bits = np.zeros((n_snr, n_ratio))
    total_bits_all = np.zeros((n_snr, n_ratio))
    total_error_symbols = np.zeros((n_snr, n_ratio))
    total_symbols_all = np.zeros((n_snr, n_ratio))
    total_error_bits_pilot = np.zeros((n_snr, n_ratio))
    total_error_symbols_pilot = np.zeros((n_snr, n_ratio))
    total_error_bits_ideal = np.zeros((n_snr, n_ratio))
    total_error_symbols_ideal = np.zeros((n_snr, n_ratio))
    nmse_r_all = np.zeros((n_snr, n_ratio, num_mc))
    nmse_v_all = np.zeros((n_snr, n_ratio, num_mc))
    mae_r_all = np.zeros((n_snr, n_ratio, num_mc))
    mae_v_all = np.zeros((n_snr, n_ratio, num_mc))
    mse_r_all = np.zeros((n_snr, n_ratio, num_mc))
    mse_v_all = np.zeros((n_snr, n_ratio, num_mc))
    detection_success_all = np.zeros((n_snr, n_ratio, num_mc), dtype=bool)
    false_alarm_occurred_all = np.zeros((n_snr, n_ratio, num_mc), dtype=bool)
    detection_rate_per_trial = np.zeros((n_snr, n_ratio, num_mc))
    fdr_per_trial = np.zeros((n_snr, n_ratio, num_mc))
    far_cell_per_trial = np.zeros((n_snr, n_ratio, num_mc))
    num_tp_all = np.zeros((n_snr, n_ratio, num_mc))
    num_fp_all = np.zeros((n_snr, n_ratio, num_mc))
    num_fn_all = np.zeros((n_snr, n_ratio, num_mc))

    total_start_time = time.time()
    for i_snr, SNR_dB in enumerate(SNR_list):
        print(f"\n*** SNR_dB = {SNR_dB} (progress: {i_snr + 1}/{n_snr}) ***")
        for i_ratio, ratio in enumerate(sep_ratio_list):
            ratio_start = time.time()
            print(f"  === sep_ratio (Δv/ΔV) = {ratio} (progress: {i_ratio + 1}/{n_ratio}) ===")
            try:
                multi_target = build_targets_for_deltaV(
                    ratio, param, r1, r2, v0, theta_deg=20.0
                )
                if not check_targets_valid(multi_target, param):
                    print(f"    Warning: ratio={ratio} targets out of valid range, skipping")
                    nmse_r_all[i_snr, i_ratio, :] = np.nan
                    nmse_v_all[i_snr, i_ratio, :] = np.nan
                    mae_r_all[i_snr, i_ratio, :] = np.nan
                    mae_v_all[i_snr, i_ratio, :] = np.nan
                    mse_r_all[i_snr, i_ratio, :] = np.nan
                    mse_v_all[i_snr, i_ratio, :] = np.nan
                    detection_success_all[i_snr, i_ratio, :] = False
                    false_alarm_occurred_all[i_snr, i_ratio, :] = False
                    num_tp_all[i_snr, i_ratio, :] = 0
                    num_fp_all[i_snr, i_ratio, :] = 0
                    num_fn_all[i_snr, i_ratio, :] = 0
                    continue
            except ValueError as e:
                print(f"    Skipping ratio={ratio}: {e}")
                nmse_r_all[i_snr, i_ratio, :] = np.nan
                nmse_v_all[i_snr, i_ratio, :] = np.nan
                mae_r_all[i_snr, i_ratio, :] = np.nan
                mae_v_all[i_snr, i_ratio, :] = np.nan
                mse_r_all[i_snr, i_ratio, :] = np.nan
                mse_v_all[i_snr, i_ratio, :] = np.nan
                detection_success_all[i_snr, i_ratio, :] = False
                false_alarm_occurred_all[i_snr, i_ratio, :] = False
                num_tp_all[i_snr, i_ratio, :] = 0
                num_fp_all[i_snr, i_ratio, :] = 0
                num_fn_all[i_snr, i_ratio, :] = 0
                continue

            param.multi_target = multi_target
            channel_seed = 42 + i_snr * 10000   # fixed target/channel/symbols for same ratio
            for mc in range(num_mc):
                noise_seed = 1224 + i_snr * 1000 + mc  # only noise varies per MC
                (
                    error_bits,
                    total_bits,
                    error_symbols,
                    total_symbols,
                    error_bits_pilot,
                    error_symbols_pilot,
                    error_bits_ideal,
                    error_symbols_ideal,
                    nmse_r,
                    nmse_v,
                    mae_r,
                    mae_v,
                    mse_r,
                    mse_v,
                    all_detect,
                    detection_success,
                    false_alarm_occurred,
                    detection_rate,
                    false_discovery_rate,
                    far_cell,
                    num_tp,
                    num_fp,
                    num_fn,
                ) = run_one_trial_deltaV(
                    SNR_dB,
                    param,
                    constellation,
                    channel_seed=channel_seed,
                    noise_seed=noise_seed,
                    range_tolerance=range_tolerance,
                    velocity_tolerance=velocity_tolerance,
                    verbose=(mc == 0 and i_ratio == 0 and i_snr == 0),
                )
                if not np.isnan(total_bits) and total_bits > 0:
                    total_error_bits[i_snr, i_ratio] += error_bits
                    total_bits_all[i_snr, i_ratio] += total_bits
                if not np.isnan(total_symbols) and total_symbols > 0:
                    total_error_symbols[i_snr, i_ratio] += error_symbols
                    total_symbols_all[i_snr, i_ratio] += total_symbols
                if not np.isnan(error_bits_pilot):
                    total_error_bits_pilot[i_snr, i_ratio] += error_bits_pilot
                if not np.isnan(error_symbols_pilot):
                    total_error_symbols_pilot[i_snr, i_ratio] += error_symbols_pilot
                if not np.isnan(error_bits_ideal):
                    total_error_bits_ideal[i_snr, i_ratio] += error_bits_ideal
                if not np.isnan(error_symbols_ideal):
                    total_error_symbols_ideal[i_snr, i_ratio] += error_symbols_ideal
                nmse_r_all[i_snr, i_ratio, mc] = nmse_r
                nmse_v_all[i_snr, i_ratio, mc] = nmse_v
                mae_r_all[i_snr, i_ratio, mc] = mae_r
                mae_v_all[i_snr, i_ratio, mc] = mae_v
                mse_r_all[i_snr, i_ratio, mc] = mse_r
                mse_v_all[i_snr, i_ratio, mc] = mse_v
                detection_success_all[i_snr, i_ratio, mc] = detection_success
                false_alarm_occurred_all[i_snr, i_ratio, mc] = false_alarm_occurred
                detection_rate_per_trial[i_snr, i_ratio, mc] = detection_rate
                fdr_per_trial[i_snr, i_ratio, mc] = false_discovery_rate
                far_cell_per_trial[i_snr, i_ratio, mc] = far_cell
                num_tp_all[i_snr, i_ratio, mc] = num_tp
                num_fp_all[i_snr, i_ratio, mc] = num_fp
                num_fn_all[i_snr, i_ratio, mc] = num_fn

                if (mc + 1) % 10 == 0 or (mc + 1) == num_mc:
                    elapsed = time.time() - ratio_start
                    print(f"    MC {mc + 1}/{num_mc} | elapsed for this ratio: {format_time(elapsed)}")
            ratio_elapsed = time.time() - ratio_start
            print(f"  ratio {ratio} done | elapsed: {format_time(ratio_elapsed)}")

    ber_avg = np.full((n_snr, n_ratio), np.nan)
    ser_avg = np.full((n_snr, n_ratio), np.nan)
    ber_avg_pilot = np.full((n_snr, n_ratio), np.nan)
    ser_avg_pilot = np.full((n_snr, n_ratio), np.nan)
    ber_avg_ideal = np.full((n_snr, n_ratio), np.nan)
    ser_avg_ideal = np.full((n_snr, n_ratio), np.nan)
    for i_s in range(n_snr):
        for i in range(n_ratio):
            if total_bits_all[i_s, i] > 0:
                ber_avg[i_s, i] = total_error_bits[i_s, i] / total_bits_all[i_s, i]
                ber_avg_pilot[i_s, i] = total_error_bits_pilot[i_s, i] / total_bits_all[i_s, i]
                ber_avg_ideal[i_s, i] = total_error_bits_ideal[i_s, i] / total_bits_all[i_s, i]
            if total_symbols_all[i_s, i] > 0:
                ser_avg[i_s, i] = total_error_symbols[i_s, i] / total_symbols_all[i_s, i]
                ser_avg_pilot[i_s, i] = total_error_symbols_pilot[i_s, i] / total_symbols_all[i_s, i]
                ser_avg_ideal[i_s, i] = total_error_symbols_ideal[i_s, i] / total_symbols_all[i_s, i]

    nmse_r_avg = np.nanmean(nmse_r_all, axis=2)
    nmse_v_avg = np.nanmean(nmse_v_all, axis=2)
    mae_r_avg = np.nanmean(mae_r_all, axis=2)
    mae_v_avg = np.nanmean(mae_v_all, axis=2)
    mse_r_avg = np.nanmean(mse_r_all, axis=2)
    mse_v_avg = np.nanmean(mse_v_all, axis=2)
    # Naming and semantics consistent with final_simu_ISAC_V3
    detection_rate_avg = np.mean(detection_success_all, axis=2)   # perfect detection rate
    far_trial_avg = np.mean(false_alarm_occurred_all, axis=2)     # trial-level false alarm rate
    pd_avg_trials = np.mean(detection_rate_per_trial, axis=2)     # per-trial average Pd
    fdr_avg_trials = np.nanmean(fdr_per_trial, axis=2)            # per-trial average FDR
    far_cell_avg = np.nanmean(far_cell_per_trial, axis=2)         # cell-level FAR
    num_tp_avg = np.mean(num_tp_all, axis=2)
    num_fp_avg = np.mean(num_fp_all, axis=2)
    num_fn_avg = np.mean(num_fn_all, axis=2)
    # Number of successful detections per SNR and ratio
    succ_cnt = np.sum(detection_success_all.astype(np.int64), axis=2)

    qam_order = param.M_QAM
    filename = f"deltaV_sweep_{qam_order}QAM_2targets_50MC_1t5_40degree_0dB.npz"
    print(f"\nSaving results to: {filename}")
    np.savez(
        filename,
        sep_ratio_list=np.array(sep_ratio_list),
        sep_v_list_mps=np.array(sep_v_list_mps),
        DeltaR=np.array(DeltaR),
        DeltaV=np.array(DeltaV),
        SNR_dB=SNR_list,
        ber_avg=ber_avg,
        ser_avg=ser_avg,
        ber_avg_pilot=ber_avg_pilot,
        ser_avg_pilot=ser_avg_pilot,
        ber_avg_ideal=ber_avg_ideal,
        ser_avg_ideal=ser_avg_ideal,
        nmse_r_avg=nmse_r_avg,
        nmse_v_avg=nmse_v_avg,
        mae_r_avg=mae_r_avg,
        mae_v_avg=mae_v_avg,
        mse_r_avg=mse_r_avg,
        mse_v_avg=mse_v_avg,
        detection_rate_avg=detection_rate_avg,
        far_trial_avg=far_trial_avg,
        pd_avg_trials=pd_avg_trials,
        fdr_avg_trials=fdr_avg_trials,
        far_cell_avg=far_cell_avg,
        num_tp_avg=num_tp_avg,
        num_fp_avg=num_fp_avg,
        num_fn_avg=num_fn_avg,
        succ_cnt=succ_cnt,
    )
    print(f"Total elapsed: {format_time(time.time() - total_start_time)}")
