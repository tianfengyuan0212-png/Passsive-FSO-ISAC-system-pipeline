"""
Record refine vs. norefine errors at SNR=12dB:
- Delay error (|tau_est - tau_true|, seconds)
- Doppler error (|fd_est - fd_true|, Hz)
- Delay phase error (rad)
- Doppler phase error (rad)
MC=1
"""
import numpy as np
from scipy.ndimage import label


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self


def os_cfar_2d(rdm, guard_d=3, guard_r=5, train_d=8, train_r=16, alpha=1.5, k_frac=0.75):
    Nd, Nr = rdm.shape
    det_mask = np.zeros_like(rdm, dtype=bool)
    half_d, half_r = train_d + guard_d, train_r + guard_r
    for d in range(half_d, Nd - half_d):
        for r in range(half_r, Nr - half_r):
            window = rdm[d - half_d:d + half_d + 1, r - half_r:r + half_r + 1]
            train_mask = np.ones_like(window, dtype=bool)
            train_mask[half_d - guard_d:half_d + guard_d + 1, half_r - guard_r:half_r + guard_r + 1] = False
            train_cells = window[train_mask]
            if train_cells.size == 0:
                continue
            k = int(np.floor(k_frac * train_cells.size))
            k = np.clip(k, 0, train_cells.size - 1)
            if rdm[d, r] > alpha * np.sort(train_cells)[k]:
                det_mask[d, r] = True
    return det_mask


def extract_targets_from_cfar_new(det_mask, spectrum_2d, min_area=40, use_energy_filter=True, energy_quantile=0.99, energy_factor=5.0):
    structure = np.ones((3, 3), dtype=int)
    labeled, num_features = label(det_mask, structure=structure)
    small_block_energy, big_blocks = [], []
    for k in range(1, num_features + 1):
        coords = np.argwhere(labeled == k)
        area = coords.shape[0]
        d_idx, r_idx = coords[:, 0], coords[:, 1]
        values = spectrum_2d[d_idx, r_idx]
        total_energy = float(values.sum())
        max_pos = np.argmax(values)
        block_info = dict(doppler_idx=int(d_idx[max_pos]), range_idx=int(r_idx[max_pos]),
                         d_min=int(d_idx.min()), d_max=int(d_idx.max()),
                         r_min=int(r_idx.min()), r_max=int(r_idx.max()),
                         area=int(area), total_energy=total_energy)
        if area < min_area:
            small_block_energy.append(total_energy)
        else:
            big_blocks.append(block_info)
    noise_energy_ref = np.quantile(np.array(small_block_energy), energy_quantile) if use_energy_filter and len(small_block_energy) > 0 else None
    targets = [blk for blk in big_blocks if noise_energy_ref is None or blk["total_energy"] >= noise_energy_ref * energy_factor]
    targets.sort(key=lambda x: (-x['total_energy'], x['range_idx'], x['doppler_idx']))
    return targets


def refine_targets_on_highres_rdm(targets_coarse, rdm_hi, scale_d, scale_r, margin_d=5, margin_r=5):
    refined = []
    for blk in targets_coarse:
        d_min_f = max(blk["d_min"] * scale_d - margin_d, 0)
        d_max_f = min((blk["d_max"] + 1) * scale_d - 1 + margin_d, rdm_hi.shape[0] - 1)
        r_min_f = max(blk["r_min"] * scale_r - margin_r, 0)
        r_max_f = min((blk["r_max"] + 1) * scale_r - 1 + margin_r, rdm_hi.shape[1] - 1)
        if d_min_f >= d_max_f or r_min_f >= r_max_f:
            continue
        patch = rdm_hi[d_min_f:d_max_f + 1, r_min_f:r_max_f + 1]
        dd, rr = np.unravel_index(np.argmax(patch), patch.shape)
        blk_ref = blk.copy()
        blk_ref["doppler_idx_hi"] = int(d_min_f + dd)
        blk_ref["range_idx_hi"] = int(r_min_f + rr)
        refined.append(blk_ref)
    return refined


def match_detections_to_truth(detected_targets, true_targets, range_tolerance=1.0, velocity_tolerance=0.2):
    """Returns matched_pairs: [(det_idx, true_idx, r_error, v_error), ...]"""
    if len(true_targets) > 0 and len(true_targets[0]) == 3:
        true_rv = [(t[0], t[1]) for t in true_targets]
    else:
        true_rv = true_targets
    num_true, num_detected = len(true_rv), len(detected_targets)
    if num_true == 0 or num_detected == 0:
        return []
    distance_matrix = np.zeros((num_detected, num_true))
    for i, (r_est, v_est) in enumerate(detected_targets):
        for j, (r_true, v_true) in enumerate(true_rv):
            er = np.abs(r_est - r_true) / range_tolerance if range_tolerance > 0 else np.abs(r_est - r_true)
            ev = np.abs(v_est - v_true) / velocity_tolerance if velocity_tolerance > 0 else np.abs(v_est - v_true)
            distance_matrix[i, j] = np.sqrt(er ** 2 + ev ** 2)
    matched_det, matched_pairs = set(), []
    for true_idx in range(num_true):
        best_det_idx = None
        best_dist = np.inf
        for det_idx in range(num_detected):
            if det_idx not in matched_det and distance_matrix[det_idx, true_idx] < best_dist:
                best_dist = distance_matrix[det_idx, true_idx]
                best_det_idx = det_idx
        if best_det_idx is not None:
            matched_det.add(best_det_idx)
            r_est, v_est = detected_targets[best_det_idx]
            r_true, v_true = true_rv[true_idx]
            matched_pairs.append((best_det_idx, true_idx, np.abs(r_est - r_true), np.abs(v_est - v_true)))
    return matched_pairs


def compute_delay_wrap_threshold(param):
    """
    Phase wraps (|Δφ|>π) at subcarrier n=N-1 when delay error exceeds this threshold (seconds).
    Δτ_wrap = 1/(2*(N-1)*Δf), corresponding to range Δr_wrap = c/(2*(N-1)*Δf)
    """
    tau_wrap = 1 / (2 * (param.N - 1) * param.delta_f)
    r_wrap = param.c * tau_wrap
    return tau_wrap, r_wrap


def compute_doppler_wrap_threshold(param):
    """
    Phase wraps (|Δφ|>π) at symbol m=M-1 when Doppler error exceeds this threshold (Hz).
    Δfd_wrap = 1/(2*(M-1)*T), corresponding to velocity Δv_wrap = c*Δfd_wrap/fc
    """
    fd_wrap = 1 / (2 * (param.M - 1) * param.T)
    v_wrap = param.c * fd_wrap / param.fc
    return fd_wrap, v_wrap


def compute_phase_errors(r_error, v_error, param):
    """
    Given r_error=|r_est-r_true|(m), v_error=|v_est-v_true|(m/s),
    compute delay phase error and Doppler phase error (averaged over m, n).
    Directly evaluates 2π·n·Δf·Δτ and 2π·m·T·Δfd in radians.
    """
    tau_error = r_error / param.c
    fd_error = v_error * param.fc / param.c
    num_pilot_symbols = param.num_pilot_symbols
    M, N = param.M, param.N

    # Delay phase error: 2*pi*n*delta_f*tau_error, averaged over n
    delay_phase_errors = [2 * np.pi * n * param.delta_f * tau_error for n in range(N)]
    delay_phase_err = np.mean(np.abs(delay_phase_errors))

    # Doppler phase error: 2*pi*m*T*fd_error, averaged over data symbols m
    doppler_phase_errors = [2 * np.pi * m * param.T * fd_error for m in range(num_pilot_symbols, M)]
    doppler_phase_err = np.mean(np.abs(doppler_phase_errors))

    return delay_phase_err, doppler_phase_err


def compute_nmse_h(r_error, v_error, param):
    """
    Given r_error=|r_est-r_true|(m), v_error=|v_est-v_true|(m/s),
    compute channel matrix NMSE(H) in dB.

    H_est[m,n] = H_true[m,n] * exp(-j2π·n·Δf·Δτ) * exp(j2π·m·T·Δfd)
    NMSE = (1/MN) * Σ_{m,n} |exp(-j2π·n·Δf·Δτ)·exp(j2π·m·T·Δfd) - 1|^2
    """
    tau_error = r_error / param.c
    fd_error  = v_error * param.fc / param.c
    n = np.arange(param.N)                          # (N,)
    m = np.arange(param.M)                          # (M,)
    phase_n = 2 * np.pi * n * param.delta_f * tau_error   # (N,)
    phase_m = 2 * np.pi * m * param.T * fd_error          # (M,)
    # error factor shape: (M, N)
    err = np.exp(-1j * phase_n)[None, :] * np.exp(1j * phase_m)[:, None] - 1
    nmse = np.mean(np.abs(err) ** 2)
    return 10 * np.log10(nmse + 1e-300)


def run_one_trial(SNR, param, seed=None):
    """Returns error lists for refine and norefine."""
    if seed is not None:
        np.random.seed(seed)

    num_pilot_symbols = param.num_pilot_symbols
    data_indices = np.repeat(np.random.randint(0, param.M_QAM, size=(1, param.M, param.N)), param.Nt, axis=0)
    X = np.squeeze(qammod_gray(param.M_QAM))[data_indices]

    # Simplified: generate channel and noise only
    H_sum, H_all = channel_matrix(param)
    Y = np.zeros((param.Nr, param.M, param.N), dtype=np.complex128)
    for m in range(param.M):
        for n in range(param.N):
            Y[:, m, n] = H_sum[:, :, m, n] @ X[:, m, n]

    noise = np.sqrt(np.mean(np.abs(Y) ** 2) / (2 * 10 ** (SNR / 10))) * (np.random.randn(*Y.shape) + 1j * np.random.randn(*Y.shape))
    Y_noisy = Y + noise

    Xp = X[:, :num_pilot_symbols, :]
    Yp = Y_noisy[:, :num_pilot_symbols, :]

    H_pilot_los = estimate_channel(Yp, Xp, param)
    H_nlos = H_pilot_los - H_all[0, :, :, :num_pilot_symbols, :]
    Yp_nlos = np.zeros((param.Nr, num_pilot_symbols, param.N), dtype=np.complex128)
    for m in range(num_pilot_symbols):
        for n in range(param.N):
            Yp_nlos[:, m, n] = H_nlos[:, :, m, n] @ Xp[:, m, n]

    G_NLOS = estimate_channel_with_pilots_pointwise(Xp, Yp_nlos)
    H_rv = compute_2d_range_doppler_spectrum(G_NLOS, param.N_I, param.M_I_pilot)
    spectrum_2d = np.sum(np.abs(H_rv) ** 2, axis=(0, 1))

    det_mask = os_cfar_2d(spectrum_2d, guard_d=4, guard_r=6, train_d=8, train_r=16, alpha=8, k_frac=0.75)
    targets_coarse = extract_targets_from_cfar_new(det_mask, spectrum_2d, min_area=40, use_energy_filter=True, energy_quantile=0.95, energy_factor=3)

    detected_targets_coarse = []
    for tgt in targets_coarse:
        r = tgt["range_idx"] * param.c / (param.N_I * param.delta_f)
        v = tgt["doppler_idx"] * param.c / (param.T * param.M_I_pilot * param.fc)
        detected_targets_coarse.append((r, v))
    detected_targets_coarse = sorted(detected_targets_coarse, key=lambda x: x[0])

    scale_d, scale_r = 10, 10
    H_rv_hi = compute_2d_range_doppler_spectrum(G_NLOS, param.N_I * scale_r, param.M_I_pilot * scale_d)
    spectrum_2d_hi = np.sum(np.abs(H_rv_hi) ** 2, axis=(0, 1))
    refined_targets = refine_targets_on_highres_rdm(targets_coarse, spectrum_2d_hi, scale_d, scale_r, margin_d=15, margin_r=15)

    detected_targets = []
    for tgt in refined_targets:
        r = tgt["range_idx_hi"] * param.c / (param.N_I * scale_r * param.delta_f)
        v = tgt["doppler_idx_hi"] * param.c / (param.T * param.M_I_pilot * scale_d * param.fc)
        detected_targets.append((r, v))
    detected_targets = sorted(detected_targets, key=lambda x: x[0])

    target_list = param.single_target if param.Is_single_target else param.multi_target
    real_targets = target_list[1:]

    # Refine
    pairs_refine = match_detections_to_truth(detected_targets, real_targets)
    refine_delay_err, refine_doppler_err, refine_delay_phase, refine_doppler_phase, refine_nmse = [], [], [], [], []
    for _, _, r_err, v_err in pairs_refine:
        refine_delay_err.append(r_err / param.c)
        refine_doppler_err.append(v_err * param.fc / param.c)
        dp, dop = compute_phase_errors(r_err, v_err, param)
        refine_delay_phase.append(dp)
        refine_doppler_phase.append(dop)
        refine_nmse.append(compute_nmse_h(r_err, v_err, param))

    # Norefine
    pairs_norefine = match_detections_to_truth(detected_targets_coarse, real_targets)
    norefine_delay_err, norefine_doppler_err, norefine_delay_phase, norefine_doppler_phase, norefine_nmse = [], [], [], [], []
    for _, _, r_err, v_err in pairs_norefine:
        norefine_delay_err.append(r_err / param.c)
        norefine_doppler_err.append(v_err * param.fc / param.c)
        dp, dop = compute_phase_errors(r_err, v_err, param)
        norefine_delay_phase.append(dp)
        norefine_doppler_phase.append(dop)
        norefine_nmse.append(compute_nmse_h(r_err, v_err, param))

    return (refine_delay_err, refine_doppler_err, refine_delay_phase, refine_doppler_phase, refine_nmse,
            norefine_delay_err, norefine_doppler_err, norefine_delay_phase, norefine_doppler_phase, norefine_nmse)


def solve_triangle(d, r, theta_tx):
    if theta_tx == 0:
        return 0, 0, 0, 0
    r1 = (r ** 2 - d ** 2) / (2 * (r - d * np.cos(theta_tx)))
    r2 = r - r1
    return np.sin(theta_tx), r1 * np.sin(theta_tx) / r2, r1, r2


def channel_matrix(param):
    M, Nt, N = param.M, param.Nt, param.N
    target_params = param.single_target if param.Is_single_target else param.multi_target
    H_all = np.zeros((len(target_params), param.Nr, param.Nt, M, N), dtype=complex)
    for l, (r, v, theta_t) in enumerate(target_params):
        sin_theta_tx, sin_theta_rx, r1, r2 = solve_triangle(param.Distance, r, theta_t)
        tau, fd = r / param.c, v * param.fc / param.c
        eF = np.sqrt(param.Arx / (2 * np.pi * (1 - np.cos(param.theta)) * (r ** 2))) if sin_theta_tx == 0 else \
             np.sqrt(param.eta * param.Arx / (2 * np.pi * (1 - np.cos(param.theta)) * (r1 ** 2) * (r2 ** 2)))
        dt = np.exp(1j * 2 * np.pi * (param.da / param.wavelength) * np.arange(Nt) * sin_theta_tx) / np.sqrt(Nt)
        dr = np.exp(1j * 2 * np.pi * (param.da / param.wavelength) * np.arange(param.Nr) * sin_theta_rx) / np.sqrt(param.Nr)
        for m in range(M):
            for n in range(N):
                H_all[l, :, :, m, n] = eF * np.exp(-1j * 2 * np.pi * n * param.delta_f * tau) * \
                    np.exp(1j * 2 * np.pi * fd * m * param.T) * np.outer(dr, dt.conj())
    return np.sum(H_all, axis=0), H_all


def estimate_channel(Y1, Xp, param):
    Nr, Nt = Y1.shape[0], Xp.shape[0]
    num_pilot_symbols, N = Y1.shape[1], Y1.shape[2]
    H_sum = np.zeros((Nr, Nt, num_pilot_symbols, N), dtype=np.complex128)
    for m in range(num_pilot_symbols):
        for n in range(N):
            y, x = Y1[:, m, n], Xp[:, m, n]
            x_energy = np.vdot(x, x).real
            for r in range(Nr):
                H_sum[r, :, m, n] = (y[r] * np.conjugate(x) / x_energy) if x_energy > 0 else 0
    return H_sum


def estimate_channel_with_pilots_pointwise(Xp, Yp):
    Nt, num_pilot_symbols, N = Xp.shape
    Nr = Yp.shape[0]
    H = np.zeros((Nr, Nt, num_pilot_symbols, N), dtype=np.complex128)
    eps = 1e-10
    for pi in range(num_pilot_symbols):
        for si in range(N):
            xp = np.where(np.abs(Xp[:, pi, si]) < eps, eps, Xp[:, pi, si])
            H[:, :, pi, si] = np.divide.outer(Yp[:, pi, si], xp)
    return H


def compute_2d_range_doppler_spectrum(H, N_I, M_I):
    H_range = np.fft.ifft(H, n=N_I, axis=-1)
    return np.fft.fft(H_range, n=M_I, axis=-2)


def qammod_gray(M):
    r = np.arange(int(np.sqrt(M)))
    r = 2 * (r - np.mean(r))
    r = np.meshgrid(r, r)
    a = r[0].copy()
    a[1::2] = np.fliplr(a[1::2])
    c = np.expand_dims(np.reshape(a + 1j * r[1], [-1]), axis=0)
    return c / np.sqrt(np.mean(np.abs(c) ** 2))


if __name__ == '__main__':
    param = AttrDict()
    param.Nt, param.Nr = 1, 1
    param.M, param.N = 256, 800
    param.wp, param.M_QAM = 16, 4
    param.c = 3e8
    param.wavelength = 1550e-9
    param.fc = param.c / param.wavelength
    param.delta_f = 1.25e6
    param.T = 1 / param.delta_f
    param.da = param.wavelength / 2
    param.eta = 1
    param.theta = 40 * np.pi / 180
    param.Arx = 0.001
    param.M_I, param.N_I = 256, 8000
    param.num_pilot_symbols = param.M // param.wp
    param.M_I_pilot = param.num_pilot_symbols * 10
    param.Is_single_target = True
    param.Distance = 30
    param.single_target = [(param.Distance, 0, 0), (35, 0.5, 20 * np.pi / 180)]
    param.multi_target = [(param.Distance, 0, 0), (35, 0.5, 20 * np.pi / 180), (37, 1, 25 * np.pi / 180), (40, 1.4, 35 * np.pi / 180)]

    SNR_dB = 10
    num_mc = 1

    # Accumulate
    refine_delay_err, refine_doppler_err, refine_delay_phase, refine_doppler_phase, refine_nmse_list = [], [], [], [], []
    norefine_delay_err, norefine_doppler_err, norefine_delay_phase, norefine_doppler_phase, norefine_nmse_list = [], [], [], [], []

    for mc in range(num_mc):
        seed = 1224 + mc
        (rd, rdo, rdp, rdop, rn,
         nd, ndo, ndp, ndop, nn) = run_one_trial(SNR_dB, param, seed=seed)
        refine_delay_err.extend(rd)
        refine_doppler_err.extend(rdo)
        refine_delay_phase.extend(rdp)
        refine_doppler_phase.extend(rdop)
        refine_nmse_list.extend(rn)
        norefine_delay_err.extend(nd)
        norefine_doppler_err.extend(ndo)
        norefine_delay_phase.extend(ndp)
        norefine_doppler_phase.extend(ndop)
        norefine_nmse_list.extend(nn)
        if (mc + 1) % 10 == 0:
            print(f"  MC {mc + 1}/{num_mc} done")

    def avg(lst):
        return np.mean(lst) if lst else np.nan

    results = {
        'refine_delay_err_s': avg(refine_delay_err),
        'refine_doppler_err_Hz': avg(refine_doppler_err),
        'refine_delay_phase_err_rad': avg(refine_delay_phase),
        'refine_doppler_phase_err_rad': avg(refine_doppler_phase),
        'refine_nmse_h_dB': avg(refine_nmse_list),
        'norefine_delay_err_s': avg(norefine_delay_err),
        'norefine_doppler_err_Hz': avg(norefine_doppler_err),
        'norefine_delay_phase_err_rad': avg(norefine_delay_phase),
        'norefine_doppler_phase_err_rad': avg(norefine_doppler_phase),
        'norefine_nmse_h_dB': avg(norefine_nmse_list),
    }

    filename = 'delay_doppler_phase_errors_12dB_1MC.npz'
    np.savez(filename, SNR_dB=SNR_dB, num_mc=num_mc, **results)

    tau_wrap, r_wrap = compute_delay_wrap_threshold(param)
    fd_wrap, v_wrap = compute_doppler_wrap_threshold(param)
    print(f"\nWrap threshold: delay error < {tau_wrap:.2e}s (range < {r_wrap:.4f}m), Doppler error < {fd_wrap:.2e}Hz (velocity < {v_wrap:.6f}m/s)")
    print(f"\nSNR={SNR_dB} dB, MC={num_mc}")
    print("Refine:    delay_err(s)={:.6e}  doppler_err(Hz)={:.6e}  delay_phase_err(rad)={:.6e}  doppler_phase_err(rad)={:.6e}  NMSE(H)={:.2f}dB".format(
        results['refine_delay_err_s'], results['refine_doppler_err_Hz'],
        results['refine_delay_phase_err_rad'], results['refine_doppler_phase_err_rad'],
        results['refine_nmse_h_dB']))
    print("Norefine:  delay_err(s)={:.6e}  doppler_err(Hz)={:.6e}  delay_phase_err(rad)={:.6e}  doppler_phase_err(rad)={:.6e}  NMSE(H)={:.2f}dB".format(
        results['norefine_delay_err_s'], results['norefine_doppler_err_Hz'],
        results['norefine_delay_phase_err_rad'], results['norefine_doppler_phase_err_rad'],
        results['norefine_nmse_h_dB']))
    print(f"Saved to: {filename}")
