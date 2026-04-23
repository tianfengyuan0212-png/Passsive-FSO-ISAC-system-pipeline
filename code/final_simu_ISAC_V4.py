import numpy as np
from scipy.io import savemat
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.colors import LogNorm
import time
import BSBL


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self

    def __str__(self):
        return self.__repr__()

    def __repr__(self):
        s = ''
        for key in self.__dict__.keys():
            s = s + key + ':' + 1 * '\t' + str(self.__dict__[key]) + '\n'

        return s


def os_cfar_2d(
        rdm,
        guard_d=3,
        guard_r=5,
        train_d=8,
        train_r=16,
        alpha=1.5,
        k_frac=0.75,
):
    """
    2D OS-CFAR on a Range-Doppler Map (RDM).

    Parameters
    ----------
    rdm : np.ndarray
        2D spectrum / range-Doppler map, shape = (Nd, Nr).
        rdm[d_idx, r_idx]: axis 0 is Doppler, axis 1 is Range.
        Recommended to use power domain (e.g. np.abs(H)**2); do not apply CFAR in dB domain.
    guard_d : int
        Guard window half-width along the Doppler (row) direction.
    guard_r : int
        Guard window half-width along the Range (column) direction.
    train_d : int
        Training window half-width along the Doppler direction (excluding guard).
    train_r : int
        Training window half-width along the Range direction (excluding guard).
    alpha : float
        Threshold scaling factor; final threshold = alpha * noise estimate.
        Should be calibrated using a noise-only simulation.
    k_frac : float
        Relative position of the k-th order statistic in OS-CFAR:
        k = floor(k_frac * N_train), where N_train is the number of training cells.
        Typical range: 0.6 ~ 0.9; 0.75 is a common compromise.

    Returns
    -------
    det_mask : np.ndarray (bool)
        Detection result matrix with the same shape as rdm; True indicates the cell
        is declared a target. Edge cells whose training window is incomplete remain False.
    noise_est : np.ndarray (float)
        Noise estimate (OS statistic) for each CUT; 0 at edges.
    threshold_map : np.ndarray (float)
        Detection threshold for each CUT; 0 at edges.
    """

    Nd, Nr = rdm.shape
    det_mask = np.zeros_like(rdm, dtype=bool)
    noise_est = np.zeros_like(rdm, dtype=rdm.dtype)
    threshold_map = np.zeros_like(rdm, dtype=rdm.dtype)

    # Total half-width (training + guard), used to determine the valid CUT range
    half_d = train_d + guard_d
    half_r = train_r + guard_r

    # Valid traversal region (excluding edges)
    d_start = half_d
    d_end = Nd - half_d  # exclusive
    r_start = half_r
    r_end = Nr - half_r  # exclusive

    for d in range(d_start, d_end):
        for r in range(r_start, r_end):
            # Large window around the current CUT (training + guard + CUT)
            d_min = d - half_d
            d_max = d + half_d + 1  # Python slice upper bound is exclusive
            r_min = r - half_r
            r_max = r + half_r + 1

            window = rdm[d_min:d_max, r_min:r_max]

            # Build training cell mask inside this window (True = training cell)
            # Window size: (2*half_d+1, 2*half_r+1)
            train_mask = np.ones_like(window, dtype=bool)

            # CUT index within the window (center)
            center_d = half_d
            center_r = half_r

            # Guard + CUT region: set to False, excluded from noise estimation
            gd_min = center_d - guard_d
            gd_max = center_d + guard_d + 1
            gr_min = center_r - guard_r
            gr_max = center_r + guard_r + 1
            train_mask[gd_min:gd_max, gr_min:gr_max] = False

            # Extract training cell values and flatten
            train_cells = window[train_mask]
            if train_cells.size == 0:
                continue  # Should not happen in practice; defensive guard

            # OS-CFAR: sort and pick the k-th smallest
            train_sorted = np.sort(train_cells)
            N_train = train_sorted.size
            k = int(np.floor(k_frac * N_train))
            if k < 0:
                k = 0
            elif k >= N_train:
                k = N_train - 1

            noise_level = train_sorted[k]
            thr = alpha * noise_level

            # Store noise estimate and threshold
            noise_est[d, r] = noise_level
            threshold_map[d, r] = thr

            # Detection decision
            if rdm[d, r] > thr:
                det_mask[d, r] = True

    return det_mask, noise_est, threshold_map


import numpy as np
from scipy.ndimage import label


def extract_targets_from_cfar(
        det_mask,
        spectrum_2d,
        min_area=40,
        max_targets=None,
        use_energy_filter=True,
        energy_quantile=0.99,
        energy_factor=5.0,
):
    """
    Extract the representative position of each connected bright blob from the
    CFAR det_mask and the raw spectrum_2d, using area + total energy as
    blob-level filtering criteria.

    Parameters
    ----------
    det_mask : np.ndarray of bool, shape = (Nd, Nr)
        CFAR detection mask; True means the cell is declared a target.
        Axis 0 = Doppler (vertical), axis 1 = Range (horizontal).
    spectrum_2d : np.ndarray, shape = (Nd, Nr)
        Raw 2D spectrum (linear power domain, abs^2), used to compute
        total energy per blob.
    min_area : int
        Area threshold to distinguish small noise blobs (area < min_area)
        from candidate target blobs (area >= min_area).
    max_targets : int or None
        If None: return all target blobs.
        If integer: return only the top max_targets blobs by total energy.
    use_energy_filter : bool
        If True, also require the candidate blob's total energy to be
        significantly higher than the small-blob noise reference energy.
    energy_quantile : float
        Quantile used to estimate the noise-blob energy upper bound,
        e.g. 0.99 = 99th percentile.
    energy_factor : float
        Candidate target blob total energy must exceed the noise reference
        by at least this factor, e.g. 5.0 means >= 5x.

    Returns
    -------
    targets : list of dict
        Each element is a target blob with fields:
        - 'doppler_idx'   : int, Doppler index of the blob representative (peak position)
        - 'range_idx'     : int, Range index of the blob representative
        - 'area'          : int, number of cells in this connected component
        - 'total_energy'  : float, sum of energy over all cells in the blob
        - 'peak_value'    : float, maximum value in the blob (reference only, not used for filtering)
    """
    if det_mask.shape != spectrum_2d.shape:
        raise ValueError("det_mask and spectrum_2d shape mismatch!")

    Nd, Nr = det_mask.shape

    # 1. Connected-component labeling: 8-connected (including diagonals)
    structure = np.ones((3, 3), dtype=int)  # 8-connected
    labeled, num_features = label(det_mask, structure=structure)

    small_block_energy = []  # total energy of noise blobs (area < min_area)
    big_blocks = []          # candidate target blob info (area >= min_area)

    for k in range(1, num_features + 1):
        coords = np.argwhere(labeled == k)
        area = coords.shape[0]

        d_idx = coords[:, 0]
        r_idx = coords[:, 1]

        values = spectrum_2d[d_idx, r_idx]
        total_energy = float(values.sum())

        # Use peak position as the representative coordinate of the blob
        max_pos = np.argmax(values)
        peak_d = int(d_idx[max_pos])
        peak_r = int(r_idx[max_pos])
        peak_val = float(values[max_pos])

        block_info = dict(
            doppler_idx=peak_d,
            range_idx=peak_r,
            area=int(area),
            total_energy=total_energy,
            peak_value=peak_val,  # reference only, not used for filtering
        )

        if area < min_area:
            small_block_energy.append(total_energy)
        else:
            big_blocks.append(block_info)

    # 2. Estimate noise energy upper bound from small-blob statistics
    noise_energy_ref = None
    if use_energy_filter and len(small_block_energy) > 0:
        small_block_energy = np.array(small_block_energy)
        # 99th percentile of noise-blob total energy
        noise_energy_ref = np.quantile(small_block_energy, energy_quantile)

    # 3. Secondary filtering for area >= min_area blobs: area + total energy
    targets = []
    for blk in big_blocks:
        if use_energy_filter and (noise_energy_ref is not None) and (noise_energy_ref > 0):
            # Require target blob energy to be at least energy_factor times the noise reference
            if blk["total_energy"] < noise_energy_ref * energy_factor:
                continue

        targets.append(blk)

    # 4. Sort by total energy descending (highest-energy target first)
    targets.sort(key=lambda x: x['total_energy'], reverse=True)

    # 5. Limit the number of targets if requested
    if (max_targets is not None) and (len(targets) > max_targets):
        targets = targets[:max_targets]

    return targets


def extract_targets_from_cfar_new(
        det_mask,
        spectrum_2d,
        min_area=40,
        max_targets=None,
        use_energy_filter=True,
        energy_quantile=0.99,
        energy_factor=5.0,
):
    """
    Extract connected-blob information from the CFAR det_mask and raw spectrum_2d.
    Unlike the original version, the peak is no longer treated as the final result;
    the low-resolution bounding box is also returned to facilitate subsequent
    peak search on the high-resolution RDM.
    """
    if det_mask.shape != spectrum_2d.shape:
        raise ValueError("det_mask and spectrum_2d shape mismatch!")

    Nd, Nr = det_mask.shape

    # 1. Connected-component labeling: 8-connected
    structure = np.ones((3, 3), dtype=int)  # 8-connected
    labeled, num_features = label(det_mask, structure=structure)

    small_block_energy = []  # total energy of noise blobs (area < min_area)
    big_blocks = []          # candidate target blob info (area >= min_area)

    for k in range(1, num_features + 1):
        coords = np.argwhere(labeled == k)
        area = coords.shape[0]

        d_idx = coords[:, 0]
        r_idx = coords[:, 1]

        values = spectrum_2d[d_idx, r_idx]
        total_energy = float(values.sum())

        # Coarse peak on low-resolution (not forced as final result)
        max_pos = np.argmax(values)
        peak_d = int(d_idx[max_pos])
        peak_r = int(r_idx[max_pos])
        peak_val = float(values[max_pos])

        # Bounding box of the low-resolution blob
        d_min = int(d_idx.min())
        d_max = int(d_idx.max())
        r_min = int(r_idx.min())
        r_max = int(r_idx.max())

        block_info = dict(
            # Coarse indices (reference / initial estimate)
            doppler_idx=peak_d,
            range_idx=peak_r,
            peak_value=peak_val,

            # Blob geometry
            d_min=d_min,
            d_max=d_max,
            r_min=r_min,
            r_max=r_max,

            # Blob statistics
            area=int(area),
            total_energy=total_energy,
        )

        if area < min_area:
            small_block_energy.append(total_energy)
        else:
            big_blocks.append(block_info)

    # 2. Estimate noise energy upper bound from small-blob statistics
    noise_energy_ref = None
    if use_energy_filter and len(small_block_energy) > 0:
        small_block_energy = np.array(small_block_energy)
        noise_energy_ref = np.quantile(small_block_energy, energy_quantile)

    # 3. Secondary filtering for area >= min_area blobs: area + total energy
    targets = []
    for blk in big_blocks:
        if use_energy_filter and (noise_energy_ref is not None) and (noise_energy_ref > 0):
            if blk["total_energy"] < noise_energy_ref * energy_factor:
                continue
        targets.append(blk)

    # 4. Sort by total energy descending
    targets.sort(key=lambda x: x['total_energy'], reverse=True)

    # 5. Limit the number of targets if requested
    if (max_targets is not None) and (len(targets) > max_targets):
        targets = targets[:max_targets]

    return targets


def refine_targets_on_highres_rdm(
        targets_coarse,
        rdm_hi,
        scale_d,
        scale_r,
        margin_d=5,
        margin_r=5,
):
    """
    Given coarse target blob information extracted by CFAR, perform a local
    peak search on the high-resolution RDM to obtain the high-resolution
    peak index for each target.

    Parameters
    ----------
    targets_coarse : list of dict
        Output of extract_targets_from_cfar; each dict must contain at least:
        - d_min, d_max, r_min, r_max (low-resolution bounding box)
        - area / total_energy statistics (copied to output unchanged)
    rdm_hi : np.ndarray, shape = (Nd_hi, Nr_hi)
        High-resolution 2D-DFT power spectrum (e.g. 1600x12800).
    scale_d, scale_r : int
        Upsampling factors along Doppler / Range, e.g. 10.
    margin_d, margin_r : int
        Extra safety margin added to the mapped high-resolution bounding box
        to handle peak shifts due to sidelobes or interpolation.

    Returns
    -------
    refined_targets : list of dict
        Same as coarse target dicts, with two additional fields:
        - 'doppler_idx_hi' : high-resolution peak Doppler index
        - 'range_idx_hi'   : high-resolution peak Range index
        Other statistical fields (area, total_energy, etc.) are inherited from coarse.
    """
    Nd_hi, Nr_hi = rdm_hi.shape
    refined_targets = []

    for blk in targets_coarse:
        d_min_c = blk["d_min"]
        d_max_c = blk["d_max"]
        r_min_c = blk["r_min"]
        r_max_c = blk["r_max"]

        # Map low-resolution bbox -> high-resolution bbox (linear scaling)
        d_min_f = d_min_c * scale_d
        d_max_f = (d_max_c + 1) * scale_d - 1  # cover all fine bins within the coarse bin
        r_min_f = r_min_c * scale_r
        r_max_f = (r_max_c + 1) * scale_r - 1

        # Add safety margin to handle sidelobe / interpolation-induced shifts
        d_min_f = max(d_min_f - margin_d, 0)
        d_max_f = min(d_max_f + margin_d, Nd_hi - 1)
        r_min_f = max(r_min_f - margin_r, 0)
        r_max_f = min(r_max_f + margin_r, Nr_hi - 1)

        if d_min_f >= d_max_f or r_min_f >= r_max_f:
            # Degenerate case; skip
            continue

        # Find peak within this high-resolution patch
        patch = rdm_hi[d_min_f:d_max_f + 1, r_min_f:r_max_f + 1]
        dd, rr = np.unravel_index(np.argmax(patch), patch.shape)
        d_peak_hi = d_min_f + dd
        r_peak_hi = r_min_f + rr

        # Copy coarse block info and append high-resolution indices
        blk_refined = blk.copy()
        blk_refined["doppler_idx_hi"] = int(d_peak_hi)
        blk_refined["range_idx_hi"] = int(r_peak_hi)

        refined_targets.append(blk_refined)

    return refined_targets


def qammod_gray(M):
    r = np.arange(np.array(np.sqrt(M)))
    r = 2 * (r - np.mean(r))
    r = np.meshgrid(r, r)
    a = r[0]
    a[1::2] = np.fliplr(a[1::2])
    constellation = np.expand_dims(np.reshape(a + 1j * r[1], [-1]), axis=0)
    norm = np.sqrt(np.mean(np.abs(constellation) ** 2))
    return constellation / norm


def qam_modulation_bits(constellation):
    """
    Build the bit mapping table for the given constellation using Gray coding.

    Returns:
    - mapping: dict { symbol: bit_array }
    """
    M = len(constellation)
    bits_per_symbol = int(np.log2(M))

    # Assume constellation order is consistent with Gray coding
    mapping = {}
    for idx, symbol in enumerate(constellation):
        bits = np.array(list(np.binary_repr(idx, width=bits_per_symbol)), dtype=int)
        mapping[symbol] = bits
    return mapping, bits_per_symbol


def compute_ber_ser(X_hat, X, constellation):
    """
    Compute BER.

    Parameters:
    - X_hat: shape (Nt, M, N), demodulated symbols
    - X: shape (Nt, M, N), transmitted symbols
    - constellation: QAM constellation (1D array)

    Returns:
    - ber: Bit Error Rate
    """
    mapping, bits_per_symbol = qam_modulation_bits(constellation)

    Nt, M, N = X.shape
    total_bits = Nt * M * N * bits_per_symbol
    total_symbols = Nt * M * N
    # flatten X, X_hat
    X_flat = X.reshape(-1)
    X_hat_flat = X_hat.reshape(-1)

    error_bits = 0
    error_symbols = 0
    for x_true, x_hat in zip(X_flat, X_hat_flat):
        # Find the nearest constellation point (guard against floating-point errors)
        x_true_sym = constellation[np.argmin(np.abs(constellation - x_true))]
        x_hat_sym = constellation[np.argmin(np.abs(constellation - x_hat))]

        # Retrieve corresponding bits
        bits_true = mapping[x_true_sym]
        bits_hat = mapping[x_hat_sym]
        if x_true_sym != x_hat_sym:
            error_symbols += 1
        # Compare
        error_bits += np.sum(bits_true != bits_hat)

    ser = error_symbols / total_symbols

    ber = error_bits / total_bits
    return ber, ser


def compute_error_counts(X_hat, X, constellation):
    """
    Compute error bit count and error symbol count (for cumulative statistics).

    Parameters:
    - X_hat: shape (Nt, M, N), demodulated symbols
    - X: shape (Nt, M, N), transmitted symbols
    - constellation: QAM constellation (1D array)

    Returns:
    - error_bits: number of bit errors
    - total_bits: total number of bits
    - error_symbols: number of symbol errors
    - total_symbols: total number of symbols
    """
    mapping, bits_per_symbol = qam_modulation_bits(constellation)

    Nt, M, N = X.shape
    total_bits = Nt * M * N * bits_per_symbol
    total_symbols = Nt * M * N
    # flatten X, X_hat
    X_flat = X.reshape(-1)
    X_hat_flat = X_hat.reshape(-1)

    error_bits = 0
    error_symbols = 0
    for x_true, x_hat in zip(X_flat, X_hat_flat):
        # Find the nearest constellation point (guard against floating-point errors)
        x_true_sym = constellation[np.argmin(np.abs(constellation - x_true))]
        x_hat_sym = constellation[np.argmin(np.abs(constellation - x_hat))]

        # Retrieve corresponding bits
        bits_true = mapping[x_true_sym]
        bits_hat = mapping[x_hat_sym]
        if x_true_sym != x_hat_sym:
            error_symbols += 1
        # Compare
        error_bits += np.sum(bits_true != bits_hat)

    return error_bits, total_bits, error_symbols, total_symbols


import numpy as np


def compute_avg_nmse(r_true_list, r_est_list, v_true_list, v_est_list):
    # Convert to numpy arrays
    r_true = np.array(r_true_list)
    r_est = np.array(r_est_list)
    v_true = np.array(v_true_list)
    v_est = np.array(v_est_list)

    # Guard against division by zero (assumes r_true/v_true are non-zero)
    nmse_r_each = np.abs(r_est - r_true) ** 2 / (np.abs(r_true) ** 2)
    nmse_v_each = np.abs(v_est - v_true) ** 2 / (np.abs(v_true) ** 2)

    # Average
    nmse_r = np.mean(nmse_r_each)
    nmse_v = np.mean(nmse_v_each)

    return nmse_r, nmse_v


def compute_avg_mae(r_true_list, r_est_list, v_true_list, v_est_list):
    """
    Compute Mean Absolute Error (MAE).

    Parameters:
    - r_true_list: list of true range values
    - r_est_list: list of estimated range values
    - v_true_list: list of true velocity values
    - v_est_list: list of estimated velocity values

    Returns:
    - mae_r: mean absolute error for range
    - mae_v: mean absolute error for velocity
    """
    # Convert to numpy arrays
    r_true = np.array(r_true_list)
    r_est = np.array(r_est_list)
    v_true = np.array(v_true_list)
    v_est = np.array(v_est_list)

    # Compute absolute errors
    mae_r = np.mean(np.abs(r_est - r_true))
    mae_v = np.mean(np.abs(v_est - v_true))

    return mae_r, mae_v


def compute_avg_mse(r_true_list, r_est_list, v_true_list, v_est_list):
    """
    Compute Mean Squared Error (MSE).

    Parameters:
    - r_true_list: list of true range values
    - r_est_list: list of estimated range values
    - v_true_list: list of true velocity values
    - v_est_list: list of estimated velocity values

    Returns:
    - mse_r: mean squared error for range
    - mse_v: mean squared error for velocity
    """
    # Convert to numpy arrays
    r_true = np.array(r_true_list)
    r_est = np.array(r_est_list)
    v_true = np.array(v_true_list)
    v_est = np.array(v_est_list)

    # Compute squared errors
    mse_r = np.mean((r_est - r_true) ** 2)
    mse_v = np.mean((v_est - v_true) ** 2)

    return mse_r, mse_v


def match_detections_to_truth(
        detected_targets,  # list of (r_est, v_est)
        true_targets,      # list of (r_true, v_true, theta) or (r_true, v_true)
        range_tolerance=1.0,    # range tolerance (m)
        velocity_tolerance=0.2, # velocity tolerance (m/s)
):
    """
    Match detected targets to ground-truth targets, and compute detection rate
    and false alarm rate.

    Parameters:
    - detected_targets: list of detected targets, format [(r_est, v_est), ...]
    - true_targets: list of ground-truth targets, format [(r, v, theta), ...] or [(r, v), ...]
    - range_tolerance: absolute range error tolerance (m)
    - velocity_tolerance: absolute velocity error tolerance (m/s)

    Returns:
    - detection_rate: Pd = TP / (TP + FN)
    - false_discovery_rate: FDR = FP / (FP + TP) = FP / num_detected
    - num_tp: True Positive count
    - num_fp: False Positive (false alarm) count
    - num_fn: False Negative (missed detection) count
    - matched_pairs: list of matched pairs [(det_idx, true_idx, r_error, v_error), ...]
    """
    # Extract r and v from ground-truth targets
    if len(true_targets) > 0 and len(true_targets[0]) == 3:
        # Format (r, v, theta)
        true_rv = [(t[0], t[1]) for t in true_targets]
    else:
        # Format (r, v)
        true_rv = true_targets

    num_true = len(true_rv)
    num_detected = len(detected_targets)

    if num_true == 0:
        # No ground-truth targets: all detections are false alarms (FDR=1)
        if num_detected == 0:
            return 1.0, 0.0, 0, 0, 0, []  # Perfect: no targets, no detections
        else:
            return 0.0, 1.0, 0, num_detected, 0, []  # All detections are false alarms

    if num_detected == 0:
        # Ground-truth targets exist but nothing detected; all missed (FDR undefined, return 0)
        return 0.0, 0.0, 0, 0, num_true, []

    # Build distance matrix: error between detected_targets[i] and true_rv[j]
    # Use a normalized combined error as the distance metric
    distance_matrix = np.zeros((num_detected, num_true))
    in_tolerance_matrix = np.zeros((num_detected, num_true), dtype=bool)

    for i, (r_est, v_est) in enumerate(detected_targets):
        for j, (r_true, v_true) in enumerate(true_rv):
            error_r = np.abs(r_est - r_true)
            error_v = np.abs(v_est - v_true)

            # Check whether within tolerance
            in_tolerance = (error_r <= range_tolerance) and (error_v <= velocity_tolerance)
            in_tolerance_matrix[i, j] = in_tolerance

            # Compute normalized combined distance (used for matching)
            normalized_r = error_r / range_tolerance if range_tolerance > 0 else error_r
            normalized_v = error_v / velocity_tolerance if velocity_tolerance > 0 else error_v
            # Euclidean distance
            distance_matrix[i, j] = np.sqrt(normalized_r ** 2 + normalized_v ** 2)

    # Greedy matching: for each ground-truth target, select the closest unmatched detection
    matched_det = set()   # already-matched detection indices
    matched_true = set()  # already-matched ground-truth indices
    matched_pairs = []    # list of matched pairs

    for true_idx in range(num_true):
        # Find the unmatched detection closest to this ground-truth target
        best_det_idx = None
        best_distance = np.inf

        for det_idx in range(num_detected):
            if det_idx not in matched_det:
                dist = distance_matrix[det_idx, true_idx]
                if dist < best_distance:
                    best_distance = dist
                    best_det_idx = det_idx

        if best_det_idx is not None:
            matched_det.add(best_det_idx)
            matched_true.add(true_idx)
            r_est, v_est = detected_targets[best_det_idx]
            r_true, v_true = true_rv[true_idx]
            r_error = np.abs(r_est - r_true)
            v_error = np.abs(v_est - v_true)
            matched_pairs.append((best_det_idx, true_idx, r_error, v_error))

    # Count TP: only matched pairs within tolerance are counted as correct detections
    num_tp = 0
    for det_idx, true_idx, r_error, v_error in matched_pairs:
        if in_tolerance_matrix[det_idx, true_idx]:
            num_tp += 1

    # Statistics
    # num_tp: matched pairs within tolerance (correct detections)
    # num_fp: false alarms = unmatched detections + matched-but-out-of-tolerance detections
    num_fp = num_detected - num_tp  # total detections - correct detections
    num_fn = num_true - num_tp      # missed detections

    # Detection rate: Pd = TP / (TP + FN) = TP / num_true
    if num_true > 0:
        detection_rate = num_tp / num_true
    else:
        detection_rate = 1.0 if num_detected == 0 else 0.0

    # False Discovery Rate: FDR = FP / (FP + TP) = FP / num_detected
    if num_detected > 0:
        false_discovery_rate = num_fp / num_detected
    else:
        false_discovery_rate = 0.0

    return detection_rate, false_discovery_rate, num_tp, num_fp, num_fn, matched_pairs


def compute_cell_level_far(det_mask, real_targets, param,
                           range_tolerance=1.0, velocity_tolerance=0.2):
    """
    Cell-level False Alarm Rate (FAR) commonly used in radar.
    Each range-Doppler cell is treated as one independent detection opportunity;
    FAR = (number of false alarm cells) / (number of target-free cells).

    Parameters:
    - det_mask: (Nd, Nr) bool, CFAR detection result; True = cell declared as target
    - real_targets: list of (r, v, theta) or (r, v), ground-truth target physical values (m, m/s)
    - param: contains N_I, M_I_pilot, delta_f, T, fc, c
    - range_tolerance: range tolerance (m), defines target neighborhood width
    - velocity_tolerance: velocity tolerance (m/s), defines target neighborhood height

    Returns:
    - far_cell: scalar, FAR = num_FA_cells / num_H0_cells; np.nan if no H0 cells
    """
    Nd, Nr = det_mask.shape
    if len(real_targets) > 0 and len(real_targets[0]) == 3:
        true_rv = [(t[0], t[1]) for t in real_targets]
    else:
        true_rv = list(real_targets) if hasattr(real_targets, '__iter__') else []

    idx_factor_r = (param.N_I * param.delta_f) / param.c
    idx_factor_v = (param.T * param.M_I_pilot * param.fc) / param.c
    range_tolerance_bins = int(np.ceil(range_tolerance * idx_factor_r))
    velocity_tolerance_bins = int(np.ceil(velocity_tolerance * idx_factor_v))

    target_cell_mask = np.zeros((Nd, Nr), dtype=bool)
    for (r, v) in true_rv:
        r_idx = int(round(r * idx_factor_r))
        v_idx = int(round(v * idx_factor_v))
        r_lo = max(0, r_idx - range_tolerance_bins)
        r_hi = min(Nr, r_idx + range_tolerance_bins + 1)
        v_lo = max(0, v_idx - velocity_tolerance_bins)
        v_hi = min(Nd, v_idx + velocity_tolerance_bins + 1)
        target_cell_mask[v_lo:v_hi, r_lo:r_hi] = True

    H0_mask = ~target_cell_mask
    num_H0 = int(H0_mask.sum())
    num_FA_cells = int((det_mask & H0_mask).sum())

    if num_H0 == 0:
        return np.nan
    return num_FA_cells / num_H0


def solve_triangle(d, r, theta_tx):
    """
    Analytically compute the supplement of the other base angle of a triangle,
    and the lengths of the two unknown sides.

    Parameters:
    - d: length of the base
    - r: sum of the other two sides (a + c)
    - theta: left base angle (radians)

    Returns:
    - (pi - phi): supplement of the right base angle (radians)
    - r1, r2: lengths of the two unknown sides
    """
    # Compute cosine of the base angle theta
    if theta_tx == 0:
        sin_theta_tx = np.sin(theta_tx)
        sin_theta_rx = 0
        r1 = 0
        r2 = 0
    else:
        cos_theta_tx = np.cos(theta_tx)
        r1 = (r ** 2 - d ** 2) / (2 * (r - d * cos_theta_tx))
        r2 = r - r1
        sin_theta_tx = np.sin(theta_tx)
        sin_theta_rx = r1 * sin_theta_tx / r2
    return sin_theta_tx, sin_theta_rx, r1, r2


def channel_matrix(param, seed=43):
    np.random.seed(seed)
    num_pilot_symbols = param.M // param.wp
    M = param.M
    Nt = param.Nt
    N = param.N

    if param.Is_single_target:
        target_params = param.single_target
    else:
        target_params = param.multi_target
    Lp = len(target_params)
    H_all = np.zeros((Lp, param.Nr, param.Nt, M, N), dtype=complex)
    for l in range(Lp):
        r, v, theta_t = target_params[l]
        sin_theta_tx, sin_theta_rx, r1, r2 = solve_triangle(param.Distance, r, theta_t)
        # Compute propagation delay tau (Eq. 16)
        temp = r1 * r2
        tau = r / param.c

        # Compute Doppler shift fd (Eq. 17)
        fd = v * param.fc / param.c

        # Compute large-scale path loss
        if sin_theta_tx == 0:
            eF = np.sqrt(param.Arx / (2 * np.pi * (1 - np.cos(param.theta)) * (r ** 2)))
        else:
            eF = np.sqrt(param.eta * param.Arx / (2 * np.pi * (1 - np.cos(param.theta)) * (r1 ** 2) * (r2 ** 2)))
        # Compute steering vectors (Eq. 8)
        dt = np.exp(1j * 2 * np.pi * (param.da / param.wavelength) * np.arange(Nt) * sin_theta_tx) / np.sqrt(
            Nt)
        dr = np.exp(1j * 2 * np.pi * (param.da / param.wavelength) * np.arange(param.Nr) * sin_theta_rx) / np.sqrt(
            param.Nr)

        # For each OFDM symbol and subcarrier
        for m in range(M):
            for n in range(N):
                # Compute channel matrix H (Eq. 7)
                H = eF * np.exp(-1j * 2 * np.pi * (n * param.delta_f) * tau) * \
                    np.exp(1j * 2 * np.pi * fd * m * param.T) * \
                    np.outer(dr, dt.conj())

                H_all[l, :, :, m, n] = H

    H_sum = np.sum(H_all, axis=0)
    return H_sum, H_all


def channel_matrix_data(param, seed=43):
    np.random.seed(seed)
    num_pilot_symbols = param.M // param.wp
    M = param.M
    Nt = param.Nt
    N = param.N

    if param.Is_single_target:
        target_params = param.single_target
    else:
        target_params = param.multi_target
    Lp = len(target_params)
    H_all = np.zeros((Lp, param.Nr, param.Nt, M - num_pilot_symbols, N), dtype=complex)
    for l in range(Lp):
        r, v, theta_t = target_params[l]
        sin_theta_tx, sin_theta_rx, r1, r2 = solve_triangle(param.Distance, r, theta_t)
        # Compute propagation delay tau (Eq. 16)
        tau = r / param.c

        # Compute Doppler shift fd (Eq. 17)
        fd = v * param.fc / param.c

        # Compute large-scale path loss
        if sin_theta_tx == 0:
            eF = np.sqrt(param.Arx / (2 * np.pi * (1 - np.cos(param.theta)) * (r ** 2)))
        else:
            eF = np.sqrt(param.eta * param.Arx / (2 * np.pi * (1 - np.cos(param.theta)) * (r1 ** 2) * (r2 ** 2)))
        # Compute steering vectors (Eq. 8)
        dt = np.exp(1j * 2 * np.pi * (param.da / param.wavelength) * np.arange(Nt) * sin_theta_tx) / np.sqrt(
            Nt)
        dr = np.exp(1j * 2 * np.pi * (param.da / param.wavelength) * np.arange(param.Nr) * sin_theta_rx) / np.sqrt(
            param.Nr)

        # For each OFDM symbol and subcarrier
        for m in range(M - num_pilot_symbols):
            for n in range(N):
                # Compute channel matrix H (Eq. 7)
                H = eF * np.exp(-1j * 2 * np.pi * (n * param.delta_f) * tau) * \
                    np.exp(1j * 2 * np.pi * fd * (m + num_pilot_symbols) * param.T) * \
                    np.outer(dr, dt.conj())

                H_all[l, :, :, m, n] = H
    H_sum = np.sum(H_all, axis=0)
    return H_sum, H_all


def channel_recover(target_params, param, seed=43):
    np.random.seed(seed)
    num_pilot_symbols = param.M // param.wp
    M = param.M
    Nt = param.Nt
    N = param.N
    Lp = len(target_params)
    H_all = np.zeros((Lp, param.Nr, param.Nt, M - num_pilot_symbols, N), dtype=complex)
    for l in range(Lp):
        r, v, b = target_params[l]
        # Compute propagation delay tau (Eq. 16)
        tau = r / param.c
        # Compute Doppler shift fd (Eq. 17)
        fd = v * param.fc / param.c

        # For each OFDM symbol and subcarrier
        for m in range(M - num_pilot_symbols):
            for n in range(N):
                # Compute channel matrix H (Eq. 7)
                H = b * np.exp(-1j * 2 * np.pi * (n * param.delta_f) * tau) * \
                    np.exp(1j * 2 * np.pi * fd * (m + num_pilot_symbols) * param.T)
                H_all[l, :, :, m, n] = H
    H_sum = np.sum(H_all, axis=0)
    return H_sum, H_all


def solve_r1_r2(r, sin_AoD, sin_AoA):
    """
    Analytically compute the lengths of the two unknown sides of a triangle.

    Parameters:
    - d: length of the base
    - r: sum of the other two sides (a + c)
    - theta: left base angle (radians)

    Returns:
    - (pi - phi): supplement of the right base angle (radians)
    - r1, r2: lengths of the two unknown sides
    """
    # Compute cosine of the base angle theta
    if sin_AoD == 0:
        r1 = 0
        r2 = 0
    else:
        r1 = r * sin_AoD / (sin_AoD + sin_AoA)
        r2 = r * sin_AoA / (sin_AoD + sin_AoA)
    return r1, r2


def ml_detector(Y, H, constellation):
    """
    ML detector for OFDM without flattening.

    Parameters:
    - Y: ndarray of shape (Nr, M, N), received signal
    - H: ndarray of shape (Nr, Nt, M, N), channel matrix
    - constellation: 1D array of complex constellation points (e.g., 16QAM)

    Returns:
    - X_hat: ndarray of shape (Nt, M, N), detected symbols
    """
    Nr, M, N = Y.shape
    Nr2, Nt, M2, N2 = H.shape
    assert Nr == Nr2 and M == M2 and N == N2, "Shape mismatch!"

    X_hat = np.zeros((Nt, M, N), dtype=complex)

    for m in range(M):
        for n in range(N):
            y_mn = Y[:, m, n]  # (Nr,)
            H_mn = H[:, :, m, n]  # (Nr, Nt)

            # Special-case Nt=1 for efficiency
            if Nt == 1:
                h_mn = H_mn[:, 0]  # (Nr,)
                distances = np.array([
                    np.linalg.norm(y_mn - h_mn * x_c) for x_c in constellation
                ])
                X_hat[0, m, n] = constellation[np.argmin(distances)]
            else:
                # Nt > 1: consider all transmit antenna symbol combinations
                # Simple version: assume independent detection per Nt
                for t in range(Nt):
                    h_mn_t = H_mn[:, t]  # (Nr,)
                    distances = np.array([
                        np.linalg.norm(y_mn - h_mn_t * x_c) for x_c in constellation
                    ])
                    X_hat[t, m, n] = constellation[np.argmin(distances)]

                # Joint detection over Nt antenna combinations is also possible
                # (exponential complexity); per-antenna detection is used here by default

    return X_hat


def estimate_channel(Y1, Xp, param):
    """
    Estimate channel matrix H_sum from received signal Y1 and pilot signal Xp.

    Parameters:
    Y1: received signal, shape (param.Nr, num_pilot_symbols, param.N)
    Xp: pilot signal, shape (param.Nt, num_pilot_symbols, param.N)
    param: system parameter object, must include couple_for_expansion

    Returns:
    H_sum: estimated channel matrix, shape (param.Nr, param.Nt, num_pilot_symbols, param.N)
    """
    # Get dimension information
    Nr = Y1.shape[0]
    Nt = Xp.shape[0]
    num_pilot_symbols = Y1.shape[1]
    N = Y1.shape[2]

    # Initialize H_sum
    H_sum = np.zeros((Nr, Nt, num_pilot_symbols, N), dtype=np.complex128)

    # Scale factor
    scale_factor = 1.0

    # Process each pilot symbol and subcarrier
    for m in range(num_pilot_symbols):
        for n in range(N):
            # Get current received and pilot signals
            y = Y1[:, m, n]  # shape (Nr,)
            x = Xp[:, m, n]  # shape (Nt,)

            # Estimate channel for each receive antenna using least squares
            # Solve: y[r] = H[r,:] @ x
            for r in range(Nr):
                # Compute x energy
                x_energy = np.vdot(x, x).real

                if x_energy > 0:
                    # LS solution: H[r,:] = y[r] * x^H / (x^H * x)
                    H_sum[r, :, m, n] = scale_factor * y[r] * np.conjugate(x) / x_energy
                else:
                    # Avoid division by zero: if x is zero, set H to zero
                    H_sum[r, :, m, n] = 0

    return H_sum


def estimate_channel_pilot_only_data(Yp, Xp, param):
    """
    Pilot-only LS channel estimation: per-subcarrier LS using pilot OFDM symbols only,
    without exploiting any sensing structure.
    Block-fading assumption: average over pilot symbols to obtain the channel estimate
    used for data symbol detection.
    Serves as a pilot-only communication benchmark.

    Parameters:
    - Yp: (Nr, num_pilot_symbols, N) pilot received signal
    - Xp: (Nt, num_pilot_symbols, N) pilot transmitted signal
    - param: contains Nr, Nt, M, num_pilot_symbols, etc.

    Returns:
    - H_data: (Nr, Nt, M - num_pilot_symbols, N) channel estimate for data symbols
    """
    H_pilot_est = estimate_channel(Yp, Xp, param)  # (Nr, Nt, num_pilot_symbols, N)
    # Block fading: average over pilot symbols per subcarrier, then broadcast to data symbol count
    M_data = param.M - param.num_pilot_symbols
    H_data = np.broadcast_to(
        np.mean(H_pilot_est, axis=2, keepdims=True),
        (param.Nr, param.Nt, M_data, param.N)
    ).copy()
    return H_data


def estimate_channel_with_pilots_pointwise(Xp, Yp):
    """
    Pointwise-division channel estimation from pilot signals Xp and Yp
    (before interpolation). Uses element-wise division of received by transmitted
    signal instead of the least-squares formula.

    Args:
        Xp: pilot transmitted signal, shape = (Nt, num_pilot_symbols, N)
            - Nt: number of transmit antennas
            - num_pilot_symbols: number of pilot symbols
            - N: number of subcarriers
        Yp: pilot received signal, shape = (Nr, num_pilot_symbols, N)
            - Nr: number of receive antennas
            - num_pilot_symbols: number of pilot symbols
            - N: number of subcarriers

    Returns:
        H: estimated channel matrix, shape = (Nr, Nt, num_pilot_symbols, N)
           H[:, :, pilot_idx, subcarrier_idx] contains the complex gain for a
           single pilot symbol and subcarrier across all (Nr, Nt) antenna pairs.
    """
    Nt, num_pilot_symbols, N = Xp.shape
    Nr, _, _ = Yp.shape

    # Initialize channel matrix H
    H = np.zeros((Nr, Nt, num_pilot_symbols, N), dtype=np.complex128)

    for pilot_idx in range(num_pilot_symbols):
        for subcarrier_idx in range(N):
            # Transmit vector for current pilot symbol & subcarrier: shape (Nt,)
            xp = Xp[:, pilot_idx, subcarrier_idx]
            # Receive vector for current pilot symbol & subcarrier: shape (Nr,)
            yp = Yp[:, pilot_idx, subcarrier_idx]

            # Handle near-zero xp[t] to avoid division by zero
            eps = 1e-10
            xp_safe = np.where(np.abs(xp) < eps, eps, xp)

            # Pointwise division: H[r,t] = yp[r] / xp[t]
            # np.divide.outer(yr, xt) -> shape (len(yr), len(xt))
            H[:, :, pilot_idx, subcarrier_idx] = np.divide.outer(yp, xp_safe)

    return H


def compute_range_domain(H, N_I):
    """
    Apply IDFT along the subcarrier dimension (axis=-1) for range estimation.

    Args:
        H: complex channel estimate, shape = (Nr, Nt, M, N)
           - Nr: number of receive antennas
           - Nt: number of transmit antennas
           - M:  number of symbols / slow-time snapshots
           - N:  number of subcarriers
        N_I: IFFT size (>= N), providing higher range resolution

    Returns:
        H_range: shape = (Nr, Nt, M, N_I)
                 The fourth dimension indexes range bins.
                 Peak detection in this domain yields range estimates.
    """
    # IFFT along subcarrier dimension => axis=-1
    H_range = np.fft.ifft(H, n=N_I, axis=-1)
    return H_range


def compute_velocity_domain(H, M_I):
    """
    Apply DFT along the symbol dimension (axis=-2) for velocity (Doppler) estimation.

    Args:
        H: complex channel estimate, shape = (Nr, Nt, M, N)
           - Nr: number of receive antennas
           - Nt: number of transmit antennas
           - M:  number of symbols (slow time)
           - N:  number of subcarriers
        M_I: FFT size (>= M), providing higher velocity resolution

    Returns:
        H_vel: shape = (Nr, Nt, M_I, N)
               Third dimension = Doppler frequency index.
               Fourth dimension = subcarrier frequency index (if no IDFT applied).
    """
    # FFT along symbol dimension => axis=-2
    H_vel = np.fft.fft(H, n=M_I, axis=-2)
    return H_vel


def compute_2d_range_doppler_spectrum(H, N_I, M_I):
    """
    Based on the ISAC-NET paper:
    1) Apply IFFT along the subcarrier dimension (axis=-1) => range domain
    2) Apply FFT  along the symbol dimension   (axis=-2) => Doppler/velocity domain

    Args:
        H: complex channel estimate, shape = (Nr, Nt, M, N)
           - Nr: number of receive antennas (can be 1)
           - Nt: number of transmit antennas (can be 1)
           - M:  number of symbols / slow-time snapshots (used for Doppler)
           - N:  number of subcarriers                  (used for range)
        N_I: IFFT size (>= N), corresponding to the range direction
        M_I: FFT  size (>= M), corresponding to the velocity direction

    Returns:
        H_rv: shape = (Nr, Nt, M_I, N_I)
              - Third dimension (M_I): Doppler frequency index
              - Fourth dimension (N_I): range index
              Peak search in the (v, r) plane yields target estimates.
    """
    # 1) IFFT along subcarrier dimension => range
    #    input:  shape = (Nr, Nt, M, N)
    #    output: shape = (Nr, Nt, M, N_I)
    H_range = np.fft.ifft(H, n=N_I, axis=-1)

    # 2) FFT along symbol dimension => velocity
    #    input:  shape = (Nr, Nt, M, N_I)
    #    output: shape = (Nr, Nt, M_I, N_I)
    H_rv = np.fft.fft(H_range, n=M_I, axis=-2)

    return H_rv


def run_one_trial(SNR, param, constellation, seed=None):
    """
    Run one simulation trial for the given SNR; return BER/SER,
    and NMSE/MAE/MSE for both refined and coarse (no-refine) r/v estimates.
    """
    if seed is not None:
        np.random.seed(seed)
    # Generate data
    num_pilot_symbols = param.num_pilot_symbols
    data_indices_data = np.random.randint(0, param.M_QAM,
                                          size=(1, param.M, param.N))
    data_indices = np.repeat(data_indices_data, param.Nt, axis=0)
    X = constellation[data_indices]

    # Channel
    H_sum, H_all = channel_matrix(param)
    Y = np.zeros((param.Nr, param.M, param.N), dtype=np.complex128)
    for m in range(param.M):
        for n in range(param.N):
            Y[:, m, n] = H_sum[:, :, m, n] @ X[:, m, n]

    # Add noise
    signal_power = np.mean(np.abs(Y) ** 2)
    noise_power = signal_power / (10 ** (SNR / 10))
    noise = np.sqrt(noise_power / 2) * (np.random.randn(*Y.shape) + 1j * np.random.randn(*Y.shape))
    Y_noisy = Y + noise

    # Split pilot / data
    Xp = X[:, :num_pilot_symbols, :]
    Xd = X[:, num_pilot_symbols:, :]
    Yp = Y_noisy[:, :num_pilot_symbols, :]
    Yd = Y_noisy[:, num_pilot_symbols:, :]

    # Channel estimation
    H_pilot_los = estimate_channel(Yp, Xp, param)
    H_nlos = H_pilot_los - H_all[0, :, :, :num_pilot_symbols, :]
    Yp_nlos = np.zeros((param.Nr, num_pilot_symbols, param.N), dtype=np.complex128)
    for m in range(num_pilot_symbols):
        for n in range(param.N):
            Yp_nlos[:, m, n] = H_nlos[:, :, m, n] @ Xp[:, m, n]

    G_NLOS = estimate_channel_with_pilots_pointwise(Xp, Yp_nlos)

    # Target detection
    H_rv_NLOS = compute_2d_range_doppler_spectrum(G_NLOS, param.N_I, param.M_I_pilot)
    spectrum_2d = np.sum(np.abs(H_rv_NLOS) ** 2, axis=(0, 1))
    detected_targets = []
    det_mask, noise_est, threshold_map = os_cfar_2d(
        spectrum_2d,
        guard_d=4,
        guard_r=6,
        train_d=8,
        train_r=16,
        alpha=8,     # placeholder; calibrate with noise-only simulation
        k_frac=0.75, # OS-CFAR k = 0.75 * N_train
    )
    '''
    plt.figure(figsize=(8, 4))
    plt.imshow(det_mask, aspect='auto', origin='lower', cmap='gray')
    plt.title("det_mask (CFAR Detection Map)")
    plt.xlabel("Range Index")
    plt.ylabel("Doppler Index")
    plt.colorbar(label="Detected (1) / Not Detected (0)")
    plt.show()
    '''
    targets_coarse = extract_targets_from_cfar_new(
        det_mask,
        spectrum_2d,
        min_area=40,      # blobs smaller than 40 cells are treated as noise
        max_targets=None,
        use_energy_filter=True,
        energy_quantile=0.95,  # 99th percentile of noise-blob total energy
        energy_factor=3        # target blob energy must be at least 5x the noise reference
    )

    print(f"Detected {len(targets_coarse)} targets (connected blobs)")
    # No-refine: use coarse RDM peak (r, v) directly for channel reconstruction and BER
    detected_targets_coarse = []
    for tgt in targets_coarse:
        v_idx = tgt["doppler_idx"]
        r_idx = tgt["range_idx"]
        r = r_idx * param.c / (param.N_I * param.delta_f)
        v = v_idx * param.c / (param.T * param.M_I_pilot * param.fc)
        detected_targets_coarse.append((r, v))
    detected_targets_coarse = sorted(detected_targets_coarse, key=lambda x: x[0])
    '''
    plt.figure(figsize=(14, 8))
    plt.imshow(spectrum_2d, aspect='auto', cmap='viridis', norm=LogNorm())
    plt.colorbar(label='Value')
    plt.title('Large array heatmap (160 x 10240)')
    plt.xlabel('Column index')
    plt.ylabel('Row index')
    plt.tight_layout()
    plt.show()
    '''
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
        r_idx = tgt["range_idx_hi"]   # Range index (column)

        # Convert to physical quantities using original formula
        r = r_idx * param.c / (param.N_I * scale_r * param.delta_f)
        v = v_idx * param.c / (param.T * param.M_I_pilot * scale_d * param.fc)

        detected_targets.append((r, v))
    '''
    # Use CFAR-extracted peaks directly on the original RDM without scaled 2D-DFT and refine
    for tgt in targets_coarse:
        v_idx = tgt["doppler_idx"]  # Doppler index (row)
        r_idx = tgt["range_idx"]    # Range index (column)

        r = r_idx * param.c / (param.N_I * param.delta_f)
        v = v_idx * param.c / (param.T * param.M_I_pilot * param.fc)

        detected_targets.append((r, v))
    '''


    '''
     while True:
        v_idx, r_idx = np.unravel_index(np.argmax(spectrum_2d), spectrum_2d.shape)
        peak_value = spectrum_2d[v_idx, r_idx]
        if peak_value <= 0:
            break
        r = r_idx * param.c / (param.N_I * param.delta_f)
        v = v_idx * param.c / (param.T * param.M_I_pilot * param.fc)
        detected_targets.append((r, v))
        r_high = min(r_idx + dr + 1, param.N_I)
        r_low = max(r_idx - dr, 0)
        spectrum_2d[:, r_low:r_high] = 0   
    '''

    detected_targets = sorted(detected_targets, key=lambda x: x[0])

    # Ground-truth r/v
    if param.Is_single_target:
        target_list = param.single_target
    else:
        target_list = param.multi_target
    real_targets = target_list[1:]

    r_true_list = [r for (r, v, theta) in real_targets]
    v_true_list = [v for (r, v, theta) in real_targets]

    # Estimated r/v
    r_list_est = [t[0] for t in detected_targets]
    v_list_est = [t[1] for t in detected_targets]

    # BSBL
    Np = param.Np
    g = param.g
    W = np.zeros((param.N, param.Nt * Np), dtype=complex)
    Xp_bsbl = Xp[0, 0, :].reshape(param.Nt, param.N)
    for n_idx in range(param.N):
        cn = np.exp(-1j * 2 * np.pi * n_idx * np.arange(1, Np + 1) / (g * param.N))
        xn = Xp_bsbl[:, n_idx]
        W[n_idx, :] = np.kron(cn.T, xn.T)

    norms = np.zeros(param.Nt * Np)
    for i in range(param.Nt * Np):
        norms[i] = np.linalg.norm(W[:, i])
        if norms[i] > 0:
            W[:, i] /= norms[i]

    blkStartLoc = np.arange(0, param.Nt * Np, param.Nt)

    # learnLambda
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
    result2 = BSBL.bsbl_fm_prior(W, Yp_bsbl, blkStartLoc, learnLambda,
                                 prior_non_zero_blks=priorNonZeroBlks)
    for i in range(param.Nt * Np):
        result2['x'][i, :] = result2['x'][i, :] / norms[i]

    # Estimate b_list
    b_list = []
    b1_est = result2['x'][idx_list[0]]
    b1 = np.sqrt(param.eta * param.Arx / (2 * np.pi * (1 - np.cos(param.theta)) * (param.Distance ** 2)))
    b_list.append(b1)

    for (r, v), idx, tau in zip(detected_targets, idx_list[1:], tau_list[1:]):
        b_est = result2['x'][idx]
        b_list.append(abs(b_est))

    # Target recovery
    target_params_est = [(param.Distance, 0, b_list[0])]
    for (r, v), b in zip(detected_targets, b_list[1:]):
        target_params_est.append((r, v, b))

    H_sum_data_est, H_all_data_est = channel_recover(target_params_est, param)
    H_sum_data_true, H_all_data_true = channel_matrix_data(param)
    mse_fm_H = (np.linalg.norm(H_sum_data_true - H_sum_data_est) /
                np.linalg.norm(H_sum_data_true)) ** 2

    # Compute detection rate and false alarm rate using matching algorithm
    range_tolerance = 1.0   # range tolerance: 1.0 m
    velocity_tolerance = 0.2  # velocity tolerance: 0.2 m/s

    detection_rate, false_discovery_rate, num_tp, num_fp, num_fn, matched_pairs = \
        match_detections_to_truth(
            detected_targets,
            real_targets,
            range_tolerance=range_tolerance,
            velocity_tolerance=velocity_tolerance
        )

    _, _, _, _, _, matched_pairs_coarse = \
        match_detections_to_truth(
            detected_targets_coarse,
            real_targets,
            range_tolerance=range_tolerance,
            velocity_tolerance=velocity_tolerance
        )

    # Radar cell-level FAR: false alarm cells / target-free cells
    far_cell = compute_cell_level_far(
        det_mask, real_targets, param,
        range_tolerance=range_tolerance,
        velocity_tolerance=velocity_tolerance
    )

    # FDR is undefined when no detections; store as nan so nanmean skips those trials
    if len(detected_targets) == 0:
        false_discovery_rate = np.nan

    # Check whether all targets are correctly detected (Pd=1.0 and FDR=0.0)
    all_detect = (detection_rate == 1.0) and (false_discovery_rate == 0.0)

    # Initialize error counts (nan when detection fails)
    error_bits = np.nan
    total_bits = np.nan
    error_symbols = np.nan
    total_symbols = np.nan
    error_bits_pilot = np.nan
    error_symbols_pilot = np.nan
    error_bits_ideal = np.nan
    error_symbols_ideal = np.nan
    error_bits_norefine = np.nan
    error_symbols_norefine = np.nan

    nmse_r = np.nan
    nmse_v = np.nan
    mae_r = np.nan
    mae_v = np.nan
    mse_r = np.nan
    mse_v = np.nan
    nmse_r_coarse = np.nan
    nmse_v_coarse = np.nan
    mae_r_coarse = np.nan
    mae_v_coarse = np.nan
    mse_r_coarse = np.nan
    mse_v_coarse = np.nan

    # Compute all metrics only when there are no false alarms and all detections succeed
    if all_detect:
        # BER/SER - 1) Estimated reconstructed channel (sensing-based)
        X_hat = ml_detector(Yd, H_sum_data_est, constellation)
        error_bits, total_bits, error_symbols, total_symbols = compute_error_counts(X_hat, Xd, constellation)

        # BER/SER - 2) Pilot-only: pilot-only LS, per-subcarrier in frequency domain, no sensing
        H_pilot_only_data = estimate_channel_pilot_only_data(Yp, Xp, param)
        X_hat_pilot = ml_detector(Yd, H_pilot_only_data, constellation)
        error_bits_pilot, _, error_symbols_pilot, _ = compute_error_counts(X_hat_pilot, Xd, constellation)

        # BER/SER - 3) Ideal: perfect channel knowledge
        X_hat_ideal = ml_detector(Yd, H_sum_data_true, constellation)
        error_bits_ideal, _, error_symbols_ideal, _ = compute_error_counts(X_hat_ideal, Xd, constellation)

        # BER/SER - 4) Sensing without refine: coarse r,v + BSBL + channel reconstruction
        tau_list_coarse = [tau1] + [r / param.c for (r, v) in detected_targets_coarse]
        idx_list_coarse = [
            int(np.clip(round(tau / tau_resolution) - 1, 0, Np - 1))
            for tau in tau_list_coarse
        ]
        priorNonZeroBlks_coarse = np.array(idx_list_coarse)
        result2_coarse = BSBL.bsbl_fm_prior(W, Yp_bsbl, blkStartLoc, learnLambda,
                                            prior_non_zero_blks=priorNonZeroBlks_coarse)
        for i in range(param.Nt * Np):
            result2_coarse['x'][i, :] = result2_coarse['x'][i, :] / norms[i]
        b_list_coarse = [b1]
        for (r, v), idx in zip(detected_targets_coarse, idx_list_coarse[1:]):
            b_est_c = result2_coarse['x'][idx]
            b_list_coarse.append(abs(b_est_c))
        target_params_est_coarse = [(param.Distance, 0, b_list_coarse[0])]
        for (r, v), b in zip(detected_targets_coarse, b_list_coarse[1:]):
            target_params_est_coarse.append((r, v, b))
        H_sum_data_est_coarse, _ = channel_recover(target_params_est_coarse, param)
        X_hat_norefine = ml_detector(Yd, H_sum_data_est_coarse, constellation)
        error_bits_norefine, _, error_symbols_norefine, _ = compute_error_counts(
            X_hat_norefine, Xd, constellation)

        # Compute NMSE, MAE, MSE using matched target pairs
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

            # Compute all error metrics
            nmse_r, nmse_v = compute_avg_nmse(
                r_true_matched, r_est_matched,
                v_true_matched, v_est_matched
            )
            mae_r, mae_v = compute_avg_mae(
                r_true_matched, r_est_matched,
                v_true_matched, v_est_matched
            )
            mse_r, mse_v = compute_avg_mse(
                r_true_matched, r_est_matched,
                v_true_matched, v_est_matched
            )

        # Coarse (no-refine) r,v NMSE / MAE / MSE, matched the same way as refined
        if len(matched_pairs_coarse) > 0:
            r_true_matched_c = []
            r_est_matched_c = []
            v_true_matched_c = []
            v_est_matched_c = []
            for det_idx, true_idx, r_err, v_err in matched_pairs_coarse:
                r_true_matched_c.append(r_true_list[true_idx])
                v_true_matched_c.append(v_true_list[true_idx])
                r_est_matched_c.append(detected_targets_coarse[det_idx][0])
                v_est_matched_c.append(detected_targets_coarse[det_idx][1])
            nmse_r_coarse, nmse_v_coarse = compute_avg_nmse(
                r_true_matched_c, r_est_matched_c,
                v_true_matched_c, v_est_matched_c
            )
            mae_r_coarse, mae_v_coarse = compute_avg_mae(
                r_true_matched_c, r_est_matched_c,
                v_true_matched_c, v_est_matched_c
            )
            mse_r_coarse, mse_v_coarse = compute_avg_mse(
                r_true_matched_c, r_est_matched_c,
                v_true_matched_c, v_est_matched_c
            )

    # ML detect

    # Return event flags (used for MC statistics)
    # Each MC trial is treated as one independent detection experiment.
    # detection_success: whether this MC trial detected all targets with no false alarms
    # false_alarm_occurred: whether any false alarm occurred in this MC trial
    detection_success = all_detect        # success = all targets detected with no false alarms
    false_alarm_occurred = (num_fp > 0)   # false alarm occurred when fp count > 0

    return (error_bits, total_bits, error_symbols, total_symbols,
            error_bits_pilot, error_symbols_pilot, error_bits_ideal, error_symbols_ideal,
            error_bits_norefine, error_symbols_norefine,
            nmse_r, nmse_v, mae_r, mae_v, mse_r, mse_v,
            nmse_r_coarse, nmse_v_coarse, mae_r_coarse, mae_v_coarse, mse_r_coarse, mse_v_coarse,
            all_detect, detection_success, false_alarm_occurred,
            detection_rate, false_discovery_rate,
            far_cell,
            num_tp, num_fp, num_fn)


if __name__ == '__main__':
    param = AttrDict()
    # System parameter setup
    # Signal parameters
    param.batch_size = 128  # batch size
    param.Nt = 1  # number of TX elements
    param.Nr = 1  # number of RX elements
    param.M = 256  # number of OFDM symbols
    param.N = 800  # number of subcarriers
    param.wp = 16  # Pilot signal length ratio
    param.M_QAM = 4 # QAM order
    param.w = int(np.log2(param.M_QAM))  # bits per symbol
    # Channel parameters
    param.c = 3e8  # speed of light
    # param.fc = 4*10e9
    # param.wavelength = param.c/param.fc  # wavelength

    param.wavelength = 1550e-9  # wavelength
    param.fc = param.c / param.wavelength  # carrier frequency
    param.delta_f = 1.25e6  # subcarrier spacing 0.8 MHz
    # param.delta_f = 120*10e3
    param.T = 1 / param.delta_f  # OFDM symbol period
    # param.Tp = 8e-7 # OFDM symbol period
    # param.Tc = 2e-7 # CP period
    param.B = param.delta_f * param.N  # bandwidth
    # param.da = 3.5e-2  # antenna spacing (m)
    param.da = param.wavelength / 2  # antenna spacing (m)
    param.eta = 1  # reflection factor
    param.theta = 40 * np.pi / 180  # half angle in rad
    param.theta_before = 0.25e-3  # half angle in rad before expansion
    param.Arx = 0.001  # receiver aperture area (m^2)
    param.M_I = 256  # number of DFT points
    param.N_I = 8000  # number of IDFT points
    param.num_pilot_symbols = param.M // param.wp
    param.M_I_pilot = param.num_pilot_symbols * 10
    # Coupling parameters and target parameters
    param.Is_coupler = True
    param.Is_single_target = True
    param.Distance = 30
    param.single_target = [(param.Distance, 0, 0),
                           (35, 0.5, 20 * np.pi / 180)]  # (r, v, theta_t)

    param.multi_target = [(param.Distance, 0, 0), (35, 0.5, 20 * np.pi / 180),
                          (37, 1, 25 * np.pi / 180),
                          (40, 1.4, 35 * np.pi / 180)]



    '''
    
    param.multi_target = [(param.Distance, 0, 0), (35, 0.5, 20 * np.pi / 180),
                          (37, 1, 25 * np.pi / 180)]

    '''
    param.threshold = 3.5e-8  # 3.5e-8 for 30m scenario, 3.5e-7 for 10m scenario
    param.dr = 70
    param.Np = 12500
    param.g = 50
    constellation = np.squeeze(qammod_gray(param.M_QAM))
    tempp = 1.4 * param.fc / param.c * param.T * 127
    dopp = np.exp(1j * 2 * np.pi * 1.4 * param.fc / param.c * param.T * 255)
    dopp2 = (np.exp(1j * 2 * np.pi * 1.40001 * param.fc / param.c * param.T)) ** 255
    dopp3 = np.exp(1j * 2 * np.pi * 0.001 * param.fc / param.c * param.T * 255)
    dopp4 = dopp3 * dopp
    delay = param.c / param.delta_f
    delay2 = np.pi / 4 / (2 * np.pi * 1e9 * 1 / param.c)
    SNR_list = np.concatenate([np.arange(0, 13, 4),np.arange(14, 21, 2)])
    #SNR_list = np.arange(20, 32, 2)
    #SNR_list = np.arange(0, 21, 4)
    num_mc = 50

    # Cumulative error counts (for computing total BER/SER)
    total_error_bits = np.zeros(len(SNR_list))    # total bit errors per SNR
    total_bits_all = np.zeros(len(SNR_list))       # total bits per SNR
    total_error_symbols = np.zeros(len(SNR_list))  # total symbol errors per SNR
    total_symbols_all = np.zeros(len(SNR_list))    # total symbols per SNR
    total_error_bits_pilot = np.zeros(len(SNR_list))
    total_error_symbols_pilot = np.zeros(len(SNR_list))
    total_error_bits_ideal = np.zeros(len(SNR_list))
    total_error_symbols_ideal = np.zeros(len(SNR_list))
    total_error_bits_norefine = np.zeros(len(SNR_list))
    total_error_symbols_norefine = np.zeros(len(SNR_list))

    nmse_r_all = np.zeros((len(SNR_list), num_mc))
    nmse_v_all = np.zeros((len(SNR_list), num_mc))
    mae_r_all = np.zeros((len(SNR_list), num_mc))
    mae_v_all = np.zeros((len(SNR_list), num_mc))
    mse_r_all = np.zeros((len(SNR_list), num_mc))
    mse_v_all = np.zeros((len(SNR_list), num_mc))
    nmse_r_coarse_all = np.zeros((len(SNR_list), num_mc))
    nmse_v_coarse_all = np.zeros((len(SNR_list), num_mc))
    mae_r_coarse_all = np.zeros((len(SNR_list), num_mc))
    mae_v_coarse_all = np.zeros((len(SNR_list), num_mc))
    mse_r_coarse_all = np.zeros((len(SNR_list), num_mc))
    mse_v_coarse_all = np.zeros((len(SNR_list), num_mc))
    detection_success_all = np.zeros((len(SNR_list), num_mc), dtype=bool)   # per-MC detection success flag
    false_alarm_occurred_all = np.zeros((len(SNR_list), num_mc), dtype=bool) # per-MC false alarm flag
    num_tp_all = np.zeros((len(SNR_list), num_mc))
    num_fp_all = np.zeros((len(SNR_list), num_mc))
    num_fn_all = np.zeros((len(SNR_list), num_mc))
    detection_rate_per_trial = np.zeros((len(SNR_list), num_mc))   # per-trial Pd
    fdr_per_trial = np.zeros((len(SNR_list), num_mc))               # per-trial FDR = FP/(FP+TP)
    far_cell_per_trial = np.zeros((len(SNR_list), num_mc))          # per-trial cell-level FAR
    non_detect = np.zeros((len(SNR_list)))


    # Time formatting helper
    def format_time(seconds):
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{minutes}m {secs}s"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            secs = int(seconds % 60)
            return f"{hours}h {minutes}m {secs}s"


    # Record total start time
    total_start_time = time.time()

    for i_snr, SNR in enumerate(SNR_list):
        count = 0
        snr_start_time = time.time()
        print(f"\n=== SNR = {SNR} dB (progress: {i_snr + 1}/{len(SNR_list)}) ===")

        for mc in range(num_mc):
            mc_start_time = time.time()
            seed = 1224 + i_snr * 1000 + mc
            (error_bits, total_bits, error_symbols, total_symbols,
             error_bits_pilot, error_symbols_pilot, error_bits_ideal, error_symbols_ideal,
             error_bits_norefine, error_symbols_norefine,
             nmse_r, nmse_v, mae_r, mae_v, mse_r, mse_v,
             nmse_r_coarse, nmse_v_coarse, mae_r_coarse, mae_v_coarse, mse_r_coarse, mse_v_coarse,
             all_detect, detection_success, false_alarm_occurred,
             detection_rate, false_discovery_rate,
             far_cell,
             num_tp, num_fp, num_fn) = \
                run_one_trial(SNR, param, constellation, seed=seed)
            mc_elapsed = time.time() - mc_start_time

            if not all_detect:
                count += 1

            # Accumulate error counts (only when detection succeeded and data is valid)
            if not np.isnan(total_bits) and total_bits > 0:
                total_error_bits[i_snr] += error_bits
                total_bits_all[i_snr] += total_bits
            if not np.isnan(total_symbols) and total_symbols > 0:
                total_error_symbols[i_snr] += error_symbols
                total_symbols_all[i_snr] += total_symbols
            if not np.isnan(error_bits_pilot):
                total_error_bits_pilot[i_snr] += error_bits_pilot
            if not np.isnan(error_symbols_pilot):
                total_error_symbols_pilot[i_snr] += error_symbols_pilot
            if not np.isnan(error_bits_ideal):
                total_error_bits_ideal[i_snr] += error_bits_ideal
            if not np.isnan(error_symbols_ideal):
                total_error_symbols_ideal[i_snr] += error_symbols_ideal
            if not np.isnan(error_bits_norefine):
                total_error_bits_norefine[i_snr] += error_bits_norefine
            if not np.isnan(error_symbols_norefine):
                total_error_symbols_norefine[i_snr] += error_symbols_norefine

            nmse_r_all[i_snr, mc] = nmse_r
            nmse_v_all[i_snr, mc] = nmse_v
            mae_r_all[i_snr, mc] = mae_r
            mae_v_all[i_snr, mc] = mae_v
            mse_r_all[i_snr, mc] = mse_r
            mse_v_all[i_snr, mc] = mse_v
            nmse_r_coarse_all[i_snr, mc] = nmse_r_coarse
            nmse_v_coarse_all[i_snr, mc] = nmse_v_coarse
            mae_r_coarse_all[i_snr, mc] = mae_r_coarse
            mae_v_coarse_all[i_snr, mc] = mae_v_coarse
            mse_r_coarse_all[i_snr, mc] = mse_r_coarse
            mse_v_coarse_all[i_snr, mc] = mse_v_coarse
            detection_success_all[i_snr, mc] = detection_success
            false_alarm_occurred_all[i_snr, mc] = false_alarm_occurred
            num_tp_all[i_snr, mc] = num_tp
            num_fp_all[i_snr, mc] = num_fp
            num_fn_all[i_snr, mc] = num_fn
            detection_rate_per_trial[i_snr, mc] = detection_rate
            fdr_per_trial[i_snr, mc] = false_discovery_rate
            far_cell_per_trial[i_snr, mc] = far_cell

            # Timing information
            snr_elapsed = time.time() - snr_start_time
            mc_remaining = num_mc - (mc + 1)
            snr_remaining = len(SNR_list) - (i_snr + 1)

            # Average MC time so far
            avg_mc_time = snr_elapsed / (mc + 1)

            # Estimated remaining time
            estimated_snr_remaining = avg_mc_time * mc_remaining
            estimated_total_remaining = estimated_snr_remaining + avg_mc_time * num_mc * snr_remaining

            # Print log (every MC trial in this version)
            if (mc + 1) % 1 == 0 or (mc + 1) == num_mc:
                print(f"  MC {mc + 1}/{num_mc} | "
                      f"this MC: {format_time(mc_elapsed)} | "
                      f"SNR elapsed: {format_time(snr_elapsed)} | "
                      f"SNR remaining: {format_time(estimated_snr_remaining)} | "
                      f"total remaining: {format_time(estimated_total_remaining)}")

        snr_total_time = time.time() - snr_start_time
        total_elapsed = time.time() - total_start_time
        print(f"  SNR {SNR} dB done | elapsed: {format_time(snr_total_time)} | total elapsed: {format_time(total_elapsed)}")
        non_detect[i_snr] = count / num_mc

    # Compute overall BER and SER (total errors / total count)
    # Only count successfully detected MC trials; failed trials are not accumulated
    ber_avg = np.full(len(SNR_list), np.nan)
    ser_avg = np.full(len(SNR_list), np.nan)
    ber_avg_pilot = np.full(len(SNR_list), np.nan)
    ser_avg_pilot = np.full(len(SNR_list), np.nan)
    ber_avg_ideal = np.full(len(SNR_list), np.nan)
    ser_avg_ideal = np.full(len(SNR_list), np.nan)
    ber_avg_norefine = np.full(len(SNR_list), np.nan)
    ser_avg_norefine = np.full(len(SNR_list), np.nan)
    for i_snr in range(len(SNR_list)):
        if total_bits_all[i_snr] > 0:
            ber_avg[i_snr] = total_error_bits[i_snr] / total_bits_all[i_snr]
            ber_avg_pilot[i_snr] = total_error_bits_pilot[i_snr] / total_bits_all[i_snr]
            ber_avg_ideal[i_snr] = total_error_bits_ideal[i_snr] / total_bits_all[i_snr]
            ber_avg_norefine[i_snr] = total_error_bits_norefine[i_snr] / total_bits_all[i_snr]
        if total_symbols_all[i_snr] > 0:
            ser_avg[i_snr] = total_error_symbols[i_snr] / total_symbols_all[i_snr]
            ser_avg_pilot[i_snr] = total_error_symbols_pilot[i_snr] / total_symbols_all[i_snr]
            ser_avg_ideal[i_snr] = total_error_symbols_ideal[i_snr] / total_symbols_all[i_snr]
            ser_avg_norefine[i_snr] = total_error_symbols_norefine[i_snr] / total_symbols_all[i_snr]

    # Average of other metrics
    nmse_r_avg = np.nanmean(nmse_r_all, axis=1)
    nmse_v_avg = np.nanmean(nmse_v_all, axis=1)
    mae_r_avg = np.nanmean(mae_r_all, axis=1)
    mae_v_avg = np.nanmean(mae_v_all, axis=1)
    mse_r_avg = np.nanmean(mse_r_all, axis=1)
    mse_v_avg = np.nanmean(mse_v_all, axis=1)
    nmse_r_avg_coarse = np.nanmean(nmse_r_coarse_all, axis=1)
    nmse_v_avg_coarse = np.nanmean(nmse_v_coarse_all, axis=1)
    mae_r_avg_coarse = np.nanmean(mae_r_coarse_all, axis=1)
    mae_v_avg_coarse = np.nanmean(mae_v_coarse_all, axis=1)
    mse_r_avg_coarse = np.nanmean(mse_r_coarse_all, axis=1)
    mse_v_avg_coarse = np.nanmean(mse_v_coarse_all, axis=1)

    # Compute detection success rate and false alarm probability from MC statistics
    # detection_rate_avg = fraction of trials with perfect detection (Pd=1 and FDR=0)
    # far_trial_avg = fraction of trials with at least one false alarm (trial-level FAR)
    detection_rate_avg = np.mean(detection_success_all, axis=1)
    far_trial_avg = np.mean(false_alarm_occurred_all, axis=1)

    # Per-trial average Pd and FDR (averaged over MC trials for each SNR)
    pd_avg_trials = np.mean(detection_rate_per_trial, axis=1)   # mean of Pd over all trials
    # FDR: only average over trials with at least one detection (nan for no-detection trials)
    fdr_avg_trials = np.nanmean(fdr_per_trial, axis=1)

    # Radar cell-level FAR: per-trial average (trial FAR = FA cells / H0 cells)
    far_cell_avg = np.nanmean(far_cell_per_trial, axis=1)

    num_tp_avg = np.mean(num_tp_all, axis=1)
    num_fp_avg = np.mean(num_fp_all, axis=1)
    num_fn_avg = np.mean(num_fn_all, axis=1)

    # Auto-generate filename from parameters
    qam_order = param.M_QAM

    # Number of actual targets (excluding the LoS path, i.e. the first element)
    if param.Is_single_target:
        target_list = param.single_target
    else:
        target_list = param.multi_target
    num_targets = len(target_list) - 1  # subtract LoS path

    # Filename: model_pipeline_{qam_order}QAM_{num_targets}targets.npz
    filename = f'model_pipeline_{qam_order}QAM_{num_targets}targets_50MC_40degree.npz'

    print(f"Saving results to: {filename}")

    np.savez(filename,
             SNR_list=SNR_list,
             ber_avg=ber_avg,
             ser_avg=ser_avg,
             ber_avg_pilot=ber_avg_pilot,
             ser_avg_pilot=ser_avg_pilot,
             ber_avg_ideal=ber_avg_ideal,
             ser_avg_ideal=ser_avg_ideal,
             ber_avg_norefine=ber_avg_norefine,
             ser_avg_norefine=ser_avg_norefine,
             nmse_r_avg=nmse_r_avg,
             nmse_v_avg=nmse_v_avg,
             mae_r_avg=mae_r_avg,
             mae_v_avg=mae_v_avg,
             mse_r_avg=mse_r_avg,
             mse_v_avg=mse_v_avg,
             nmse_r_avg_coarse=nmse_r_avg_coarse,
             nmse_v_avg_coarse=nmse_v_avg_coarse,
             mae_r_avg_coarse=mae_r_avg_coarse,
             mae_v_avg_coarse=mae_v_avg_coarse,
             mse_r_avg_coarse=mse_r_avg_coarse,
             mse_v_avg_coarse=mse_v_avg_coarse,
             num_error=non_detect,
             detection_rate_avg=detection_rate_avg,   # perfect detection rate: Pd=1 and FDR=0
             far_trial_avg=far_trial_avg,             # trial-level FAR: fraction of trials with >=1 FA
             pd_avg_trials=pd_avg_trials,             # per-trial average Pd = mean(TP/(TP+FN))
             fdr_avg_trials=fdr_avg_trials,           # per-trial average FDR = mean(FP/(FP+TP)), detection trials only
             far_cell_avg=far_cell_avg,               # cell-level FAR: FA cells / H0 cells, per-trial average
             num_tp_avg=num_tp_avg,
             num_fp_avg=num_fp_avg,
             num_fn_avg=num_fn_avg)

    # figure
    plt.figure()
    plt.semilogy(SNR_list, ber_avg, 'o-', label='Sensing (reconstructed, w/ refine)')
    plt.semilogy(SNR_list, ber_avg_norefine, 'v-', label='Sensing (reconstructed, w/o refine)')
    plt.semilogy(SNR_list, ber_avg_pilot, 's-', label='Pilot-only LS')
    plt.semilogy(SNR_list, ber_avg_ideal, '^-', label='Ideal channel')
    plt.xlabel('SNR (dB)')
    plt.ylabel('BER')
    plt.legend()
    plt.grid(True, which='both')

    plt.figure()
    plt.semilogy(SNR_list, ser_avg, 'o-', label='Sensing (reconstructed, w/ refine)')
    plt.semilogy(SNR_list, ser_avg_norefine, 'v-', label='Sensing (reconstructed, w/o refine)')
    plt.semilogy(SNR_list, ser_avg_pilot, 's-', label='Pilot-only LS')
    plt.semilogy(SNR_list, ser_avg_ideal, '^-', label='Ideal channel')
    plt.xlabel('SNR (dB)')
    plt.ylabel('SER')
    plt.legend()
    plt.grid(True, which='both')

    plt.figure()
    plt.plot(SNR_list, nmse_r_avg, 'o-')
    plt.xlabel('SNR (dB)')
    plt.ylabel('NMSE r')
    plt.grid(True)

    plt.figure()
    plt.plot(SNR_list, nmse_v_avg, 's-')
    plt.xlabel('SNR (dB)')
    plt.ylabel('NMSE v')
    plt.grid(True)

    plt.figure()
    plt.plot(SNR_list, detection_rate_avg, 'o-', label='Detection Rate (Pd)')
    plt.xlabel('SNR (dB)')
    plt.ylabel('Detection Rate')
    plt.title('Detection Rate vs SNR')
    plt.ylim([0, 1.1])
    plt.grid(True)
    plt.legend()

    plt.figure()
    plt.plot(SNR_list, far_trial_avg, 's-', label='Trial FAR (frac. trials with >=1 FA)', color='red')
    plt.xlabel('SNR (dB)')
    plt.ylabel('Rate')
    plt.title('Trial-level FAR: fraction of trials with >=1 false alarm')
    plt.ylim([0, max(1.0, np.nanmax(far_trial_avg) * 1.1)])
    plt.grid(True)
    plt.legend()

    plt.figure()
    valid = ~np.isnan(fdr_avg_trials)
    if np.any(valid):
        plt.plot(SNR_list[valid], fdr_avg_trials[valid], '^-', label='FDR (mean over trials with detections)', color='purple')
    plt.xlabel('SNR (dB)')
    plt.ylabel('False Discovery Rate')
    plt.title('FDR = FP/(FP+TP), avg over trials that had >=1 detection')
    plt.ylim([0, 1.05])
    plt.grid(True)
    plt.legend()

    plt.figure()
    valid_far = ~np.isnan(far_cell_avg)
    if np.any(valid_far):
        plt.semilogy(SNR_list[valid_far], np.maximum(far_cell_avg[valid_far], 1e-10), 'd-', label='Cell-level FAR', color='orange')
    plt.xlabel('SNR (dB)')
    plt.ylabel('Cell-level FAR')
    plt.title('Radar FAR = (FA cells) / (H0 cells), avg over trials')
    plt.grid(True, which='both')
    plt.legend()

    plt.figure()
    plt.plot(SNR_list, detection_rate_avg, 'o-', label='Detection Rate (Pd)')
    plt.plot(SNR_list, 1 - far_trial_avg, 's-', label='1 - Trial FAR', color='green')
    plt.xlabel('SNR (dB)')
    plt.ylabel('Rate')
    plt.title('Detection Performance vs SNR')
    plt.ylim([0, 1.1])
    plt.grid(True)
    plt.legend()

    plt.figure()
    plt.semilogy(SNR_list, mae_r_avg, 'o-', label='MAE Range')
    plt.xlabel('SNR (dB)')
    plt.ylabel('MAE Range (m)')
    plt.title('Mean Absolute Error (Range) vs SNR')
    plt.grid(True, which='both')
    plt.legend()

    plt.figure()
    plt.semilogy(SNR_list, mae_v_avg, 's-', label='MAE Velocity', color='orange')
    plt.xlabel('SNR (dB)')
    plt.ylabel('MAE Velocity (m/s)')
    plt.title('Mean Absolute Error (Velocity) vs SNR')
    plt.grid(True, which='both')
    plt.legend()

    plt.figure()
    plt.semilogy(SNR_list, mse_r_avg, 'o-', label='MSE Range')
    plt.xlabel('SNR (dB)')
    plt.ylabel('MSE Range (m^2)')
    plt.title('Mean Squared Error (Range) vs SNR')
    plt.grid(True, which='both')
    plt.legend()

    plt.figure()
    plt.semilogy(SNR_list, mse_v_avg, 's-', label='MSE Velocity', color='orange')
    plt.xlabel('SNR (dB)')
    plt.ylabel('MSE Velocity ((m/s)^2)')
    plt.title('Mean Squared Error (Velocity) vs SNR')
    plt.grid(True, which='both')
    plt.legend()
    plt.show()
