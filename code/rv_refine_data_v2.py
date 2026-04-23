"""
Generate datasets for training a CNN to refine (range, velocity) estimates.
Single-target setup: learn sub-bin offsets from high-resolution RDM patches.
"""

import numpy as np
import copy
import time
import matplotlib.pyplot as plt

# Import required functions and objects from ISAC.py
from final_simu_ISAC_V4 import (
    AttrDict,
    os_cfar_2d,
    extract_targets_from_cfar_new,
    refine_targets_on_highres_rdm,
    qammod_gray,
    compute_2d_range_doppler_spectrum,
    estimate_channel,
    estimate_channel_with_pilots_pointwise,
    channel_matrix,
)

# Import geometry utilities from ISAC_sensing_analysis.py
from ISAC_sensing_analysis import xy_to_geometry, generate_triangle_grid

# Constant definitions
LABEL_SCALE = 6.0  # Normalization factor: label range [-1, 1] corresponds to [-6, 6] bins


def copy_attrdict(original):
    """
    Correctly copy an AttrDict object.
    Due to AttrDict's special implementation (__dict__ = self),
    a custom copy function is required.
    """
    new_dict = AttrDict()
    # Copy all key-value pairs
    for key, value in original.items():
        if isinstance(value, (list, tuple)):
            # Shallow copy for lists and tuples
            new_dict[key] = type(value)(value)
        elif isinstance(value, dict):
            # Recursive copy for dicts
            new_dict[key] = copy_attrdict(value) if isinstance(value, AttrDict) else dict(value)
        else:
            # Direct assignment for other types
            new_dict[key] = value
    return new_dict


def crop_patch_around_peak(spectrum_2d_high, v_idx_hi, r_idx_hi, patch_size=64):
    """
    Crop a square patch centered at the peak position from the high-resolution RDM.

    Parameters:
    - spectrum_2d_high: 2D high-resolution RDM, shape = (Nd_hi, Nr_hi)
    - v_idx_hi: peak index in the Doppler direction (row)
    - r_idx_hi: peak index in the Range direction (column)
    - patch_size: side length of the patch (must be even for symmetric centering)

    Returns:
    - patch: 2D array of shape (patch_size, patch_size), dtype float32
    """
    Nd_hi, Nr_hi = spectrum_2d_high.shape
    half_size = patch_size // 2

    # Compute crop window boundaries
    v_min = max(0, v_idx_hi - half_size)
    v_max = min(Nd_hi, v_idx_hi + half_size)
    r_min = max(0, r_idx_hi - half_size)
    r_max = min(Nr_hi, r_idx_hi + half_size)

    # Crop
    patch = spectrum_2d_high[v_min:v_max, r_min:r_max].copy()

    # Pad if cropped patch is smaller than patch_size
    pad_v_before = half_size - (v_idx_hi - v_min)
    pad_v_after = half_size - (v_max - v_idx_hi - 1)
    pad_r_before = half_size - (r_idx_hi - r_min)
    pad_r_after = half_size - (r_max - r_idx_hi - 1)

    # Ensure padding values are non-negative
    pad_v_before = max(0, pad_v_before)
    pad_v_after = max(0, pad_v_after)
    pad_r_before = max(0, pad_r_before)
    pad_r_after = max(0, pad_r_after)

    # Apply padding if needed
    if pad_v_before > 0 or pad_v_after > 0 or pad_r_before > 0 or pad_r_after > 0:
        patch = np.pad(patch,
                      ((pad_v_before, pad_v_after), (pad_r_before, pad_r_after)),
                      mode='constant', constant_values=0.0)

    # Ensure correct output size
    if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
        # Clip or fill to correct size if still wrong
        patch_resized = np.zeros((patch_size, patch_size), dtype=patch.dtype)
        h_src, w_src = patch.shape
        h_dst, w_dst = patch_size, patch_size
        h_min = min(h_src, h_dst)
        w_min = min(w_src, w_dst)
        patch_resized[:h_min, :w_min] = patch[:h_min, :w_min]
        patch = patch_resized

    return patch.astype(np.float32)


def normalize_patch(patch: np.ndarray) -> np.ndarray:
    """
    Apply log compression and max normalization to a patch.

    Parameters:
    - patch: 2D array, shape (H, W)

    Returns:
    - normalized: float32 2D array; peak scaled to 1.0 for non-empty patches;
                  all-zero for all-zero inputs
    """
    # float64: even a very weak but non-zero patch should retain max normalization
    # after log1p, rather than collapsing to near-zero constant
    patch_log = np.log1p(np.asarray(patch, dtype=np.float64))
    max_val = float(patch_log.max())
    if max_val > 0.0:
        normalized = (patch_log / max_val).astype(np.float32)
    else:
        normalized = np.zeros_like(patch, dtype=np.float32)

    return normalized


def point_in_triangle(px, py, v1, v2, v3):
    """
    Check whether a point is inside a triangle using barycentric coordinates.

    Parameters:
    - px, py: coordinates of the point to test
    - v1, v2, v3: vertices of the triangle, each as (x, y) array or tuple

    Returns:
    - bool: True if the point is inside the triangle
    """
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

    d1 = sign([px, py], v1, v2)
    d2 = sign([px, py], v2, v3)
    d3 = sign([px, py], v3, v1)

    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)

    return not (has_neg and has_pos)


def sample_random_target_xy(Distance: float,
                            theta_tx_deg: float,
                            theta_rx_deg: float,
                            max_trials: int = 1000):
    """
    Randomly sample a target position (x, y) inside the triangular region.

    Parameters:
    - Distance: distance from transmitter to receiver (base length)
    - theta_tx_deg: transmit angle (degrees)
    - theta_rx_deg: receive angle (degrees)
    - max_trials: maximum number of sampling attempts

    Returns:
    - (x, y): target position coordinates
    """
    theta_tx = np.deg2rad(theta_tx_deg)
    theta_rx = np.deg2rad(theta_rx_deg)

    # Transmitter at (0, 0), receiver at (Distance, 0)
    tx_pos = np.array([0, 0])
    rx_pos = np.array([Distance, 0])

    # Direction vectors of the two rays
    tx_dir = np.array([np.cos(theta_tx), np.sin(theta_tx)])
    rx_dir = np.array([-np.cos(theta_rx), np.sin(theta_rx)])

    # Intersection of the two rays (upper bound of target position)
    A = np.array([[tx_dir[0], -rx_dir[0]],
                  [tx_dir[1], -rx_dir[1]]])
    b = rx_pos - tx_pos

    if np.abs(np.linalg.det(A)) < 1e-10:
        # Parallel rays: use approximation
        x_min, x_max = 0, Distance
        y_min, y_max = 0, Distance * np.tan(max(theta_tx, theta_rx))
        intersection = np.array([Distance / 2, y_max])
    else:
        t = np.linalg.solve(A, b)
        intersection = tx_pos + t[0] * tx_dir
        x_min, x_max = 0, max(Distance, intersection[0])
        y_min, y_max = 0, max(0, intersection[1])

    # Triangle vertices
    triangle_vertices = np.array([
        tx_pos,        # transmitter
        rx_pos,        # receiver
        intersection   # apex
    ])

    # Sample uniformly inside the bounding box until a point inside the triangle is found
    for _ in range(max_trials):
        x = np.random.uniform(x_min, x_max)
        y = np.random.uniform(max(0.01, y_min), y_max)

        if point_in_triangle(x, y, tx_pos, rx_pos, intersection):
            # Verify geometric validity
            r1 = np.sqrt(x ** 2 + y ** 2)
            r2 = np.sqrt((x - Distance) ** 2 + y ** 2)
            r = r1 + r2

            if r1 > 0.1 and r2 > 0.1 and r < Distance * 3 and y > 0:
                return (x, y)

    # Fallback: return a default near the triangle center
    return (Distance / 2, (y_min + y_max) / 2)


def sample_single_target_param(base_param, theta_tx_deg=50.0, theta_rx_deg=50.0, v_range=(0.5, 1.4)):
    """
    Sample single-target parameters.

    Parameters:
    - base_param: base parameter object
    - theta_tx_deg: transmit angle (degrees)
    - theta_rx_deg: receive angle (degrees)
    - v_range: velocity range (v_min, v_max) in m/s

    Returns:
    - r_true: true range (total path length)
    - v_true: true velocity
    - theta_tx: transmit angle (radians)
    - (target_x, target_y): target position coordinates
    """
    Distance = base_param.Distance

    # Randomly sample target position
    target_x, target_y = sample_random_target_xy(Distance, theta_tx_deg, theta_rx_deg)

    # Compute geometric parameters
    r1, r2, r_true, sin_AoD, sin_AoA, theta_tx, theta_rx = xy_to_geometry(
        target_x, target_y, Distance
    )

    # Randomly sample velocity
    v_true = np.random.uniform(v_range[0], v_range[1])

    return r_true, v_true, theta_tx, (target_x, target_y)


def run_sensing_trial_for_dataset(SNR,
                                  base_param,
                                  constellation,
                                  target_x,
                                  target_y,
                                  v_true,
                                  seed=None,
                                  scale_d=10,
                                  scale_r=10):
    """
    Execute a single sensing trial for dataset generation.

    Parameters:
    - SNR: signal-to-noise ratio (dB)
    - base_param: base parameter object
    - constellation: QAM constellation
    - target_x, target_y: target position coordinates
    - v_true: true target velocity
    - seed: random seed
    - scale_d, scale_r: high-resolution upsampling factors

    Returns:
    - r_true: true range
    - v_true: true velocity
    - spectrum_2d_high: high-resolution 2D RDM
    - refined_targets: list of refined targets
    - local_param: parameter object used
    - scale_d, scale_r: upsampling factors
    """
    if seed is not None:
        np.random.seed(seed)

    # 1. Create a copy of parameters (use custom copy due to AttrDict deepcopy issues)
    local_param = copy_attrdict(base_param)

    # 2. Compute geometric parameters
    r1, r2, r_true, sin_AoD, sin_AoA, theta_tx, theta_rx = xy_to_geometry(
        target_x, target_y, local_param.Distance
    )

    # 3. Set up single-target configuration
    local_param.Is_single_target = True
    local_param.single_target = [
        (local_param.Distance, 0.0, 0.0),  # LoS path
        (r_true, v_true, theta_tx)         # NLoS target
    ]

    # 4. Generate random QAM symbols
    num_pilot_symbols = local_param.num_pilot_symbols
    data_indices_data = np.random.randint(0, local_param.M_QAM,
                                         size=(1, local_param.M, local_param.N))
    data_indices = np.repeat(data_indices_data, local_param.Nt, axis=0)
    X = constellation[data_indices]

    # 5. Generate channel and received signal
    H_sum, H_all = channel_matrix(local_param, seed=seed)
    Y = np.zeros((local_param.Nr, local_param.M, local_param.N), dtype=np.complex128)
    for m in range(local_param.M):
        for n in range(local_param.N):
            Y[:, m, n] = H_sum[:, :, m, n] @ X[:, m, n]

    # 6. Add noise
    signal_power = np.mean(np.abs(Y) ** 2)
    noise_power = signal_power / (10 ** (SNR / 10))
    noise = np.sqrt(noise_power / 2) * (np.random.randn(*Y.shape) + 1j * np.random.randn(*Y.shape))
    Y_noisy = Y + noise

    # 7. Split pilot / data
    Xp = X[:, :num_pilot_symbols, :]
    Yp = Y_noisy[:, :num_pilot_symbols, :]

    # 8. Channel estimation
    H_pilot_los = estimate_channel(Yp, Xp, local_param)
    H_nlos = H_pilot_los - H_all[0, :, :, :num_pilot_symbols, :]
    Yp_nlos = np.zeros((local_param.Nr, num_pilot_symbols, local_param.N), dtype=np.complex128)
    for m in range(num_pilot_symbols):
        for n in range(local_param.N):
            Yp_nlos[:, m, n] = H_nlos[:, :, m, n] @ Xp[:, m, n]

    G_NLOS = estimate_channel_with_pilots_pointwise(Xp, Yp_nlos)

    # 9. Low-resolution NLoS 2D RDM
    H_rv_NLOS = compute_2d_range_doppler_spectrum(G_NLOS, local_param.N_I, local_param.M_I_pilot)
    spectrum_2d = np.sum(np.abs(H_rv_NLOS) ** 2, axis=(0, 1))

    # OS-CFAR + coarse target extraction
    det_mask, noise_est, threshold_map = os_cfar_2d(
        spectrum_2d,
        guard_d=4,
        guard_r=6,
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
        energy_factor=3
    )

    # 10. High-resolution NLoS 2D RDM
    H_rv_NLOS_high = compute_2d_range_doppler_spectrum(
        G_NLOS,
        local_param.N_I * scale_r,
        local_param.M_I_pilot * scale_d
    )
    spectrum_2d_high = np.sum(np.abs(H_rv_NLOS_high) ** 2, axis=(0, 1))

    # Refine targets
    refined_targets = refine_targets_on_highres_rdm(
        targets_coarse,
        spectrum_2d_high,
        scale_d=scale_d,
        scale_r=scale_r,
        margin_d=15,
        margin_r=15,
    )
    detected_targets=[]
    for tgt in refined_targets:
        v_idx = tgt["doppler_idx_hi"]  # Doppler index (row)
        r_idx = tgt["range_idx_hi"]   # Range index (column)

        # Convert to physical quantities
        r = r_idx * local_param.c / (local_param.N_I * scale_r * local_param.delta_f)
        v = v_idx * local_param.c / (local_param.T * local_param.M_I_pilot * scale_d * local_param.fc)

        detected_targets.append((r, v))

    return r_true, v_true, spectrum_2d_high, refined_targets, local_param, scale_d, scale_r, detected_targets


def compute_normalized_offsets(r_true,
                               v_true,
                               tgt_refined: dict,
                               local_param,
                               scale_d: int,
                               scale_r: int) -> (float, float):
    """
    Compute normalized sub-bin offsets.

    Parameters:
    - r_true: true range
    - v_true: true velocity
    - tgt_refined: refined target dict containing 'range_idx_hi' and 'doppler_idx_hi'
    - local_param: parameter object used
    - scale_d, scale_r: upsampling factors

    Returns:
    - (delta_r_norm, delta_v_norm): normalized range and velocity offsets
    """
    # Compute true high-resolution bin index
    # For range:
    idx_factor_r = (local_param.N_I * scale_r * local_param.delta_f) / local_param.c
    r_true_idx_sub = r_true * idx_factor_r

    # For velocity:
    idx_factor_v = (local_param.T * local_param.M_I_pilot * scale_d * local_param.fc) / local_param.c
    v_true_idx_sub = v_true * idx_factor_v

    # Peak indices
    r_peak_idx = tgt_refined["range_idx_hi"]
    v_peak_idx = tgt_refined["doppler_idx_hi"]

    # Compute bin offsets
    delta_r_bin = r_true_idx_sub - r_peak_idx
    delta_v_bin = v_true_idx_sub - v_peak_idx

    # Normalize
    delta_r_norm = delta_r_bin / LABEL_SCALE
    delta_v_norm = delta_v_bin / LABEL_SCALE

    return delta_r_norm, delta_v_norm


def generate_rv_refine_dataset(num_samples: int,
                               base_param,
                               constellation,
                               save_path: str = "rv_refine_dataset.npz",
                               snr_list=None,
                               snr_weights=None,
                               patch_size: int = 64,
                               theta_tx_deg: float = 50.0,
                               theta_rx_deg: float = 50.0,
                               grid_size: int = 15,
                               max_retries: int = 3,
                               max_failures: int = None,
                               max_consecutive_failures: int = 20):
    """
    Generate a dataset for RV refinement.

    Parameters:
    - num_samples: total number of samples to generate
    - base_param: base parameter object (imported from ISAC)
    - constellation: QAM constellation (imported from ISAC)
    - save_path: save path
    - snr_list: list of SNR values (dB); uses [10, 20, 30, 40] if None
    - snr_weights: SNR weight dict, e.g. {8: 0.35, 12: 0.30, 16: 0.25, 20: 0.10};
                  uniform sampling if None
    - patch_size: patch side length
    - theta_tx_deg, theta_rx_deg: geometry angles defining the triangular region
    - grid_size: grid density (consistent with ISAC_sensing_analysis.py, default 15)
    - max_retries: maximum retries per sample (default 3)
    - max_failures: total failure count limit; no limit if None (default None)
    - max_consecutive_failures: max consecutive failures before warning (default 20)

    Returns:
    - None; saves directly to a .npz file
    """
    # Initialize lists
    patches_list = []
    labels_list = []
    snr_list_data = []  # record SNR for each sample

    # Default SNR list
    if snr_list is None:
        snr_list = [10, 20, 30, 40]

    # Handle SNR weights
    use_weighted_sampling = False
    snr_values_for_sampling = None
    snr_weights_normalized = None

    if snr_weights is not None:
        # Validate weight dict
        if not isinstance(snr_weights, dict):
            raise ValueError("snr_weights must be a dict, e.g. {8: 0.35, 12: 0.30, 16: 0.25, 20: 0.10}")

        # Check that weights cover all SNRs
        snr_set = set(snr_list)
        weight_set = set(snr_weights.keys())
        if not weight_set.issubset(snr_set):
            raise ValueError(f"SNR values {weight_set - snr_set} in snr_weights are not in snr_list {snr_list}")

        # Normalize weights
        snr_values_for_sampling = list(snr_weights.keys())
        weights_list = [snr_weights[snr] for snr in snr_values_for_sampling]
        total_weight = sum(weights_list)
        if total_weight <= 0:
            raise ValueError("Total weight in snr_weights must be greater than 0")
        snr_weights_normalized = [w / total_weight for w in weights_list]
        use_weighted_sampling = True

        print(f"\nSNR sampling strategy: weighted sampling")
        print(f"  SNR weight configuration:")
        for snr, weight in zip(snr_values_for_sampling, snr_weights_normalized):
            expected_samples = int(num_samples * weight)
            print(f"    {snr} dB: {weight*100:.1f}% (expected ~{expected_samples} samples)")
    else:
        print(f"\nSNR sampling strategy: uniform (equal probability per SNR)")

    # Generate triangular grid points (same grid as ISAC_sensing_analysis.py)
    print(f"Generating triangular grid points (grid_size={grid_size})...")
    points, triangle_vertices = generate_triangle_grid(
        base_param.Distance, theta_tx_deg, theta_rx_deg, grid_size=grid_size
    )
    print(f"Generated {len(points)} valid grid points")

    # Extract (x, y) coordinate list for later random sampling
    grid_points_xy = [(p[0], p[1]) for p in points]

    # Visualize grid point distribution
    print("\nVisualizing grid point distribution...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    # Draw triangle boundary
    triangle = plt.Polygon(triangle_vertices, fill=False, edgecolor='blue',
                          linewidth=2, linestyle='--', label='Triangle Boundary')
    ax.add_patch(triangle)

    # Draw transmitter and receiver positions
    tx_pos = triangle_vertices[0]
    rx_pos = triangle_vertices[1]
    ax.scatter(tx_pos[0], tx_pos[1], c='red', s=200, marker='s',
              label='Transmitter (TX)', zorder=5, edgecolors='black', linewidths=2)
    ax.scatter(rx_pos[0], rx_pos[1], c='green', s=200, marker='s',
              label='Receiver (RX)', zorder=5, edgecolors='black', linewidths=2)

    # Draw grid points
    x_coords = [p[0] for p in grid_points_xy]
    y_coords = [p[1] for p in grid_points_xy]
    ax.scatter(x_coords, y_coords, c='orange', s=50, alpha=0.7,
              label=f'Grid Points (n={len(grid_points_xy)})', zorder=3,
              edgecolors='black', linewidths=0.5)

    # Set figure properties
    ax.set_xlabel('x (m)', fontsize=12)
    ax.set_ylabel('y (m)', fontsize=12)
    ax.set_title(f'Grid Points Distribution (grid_size={grid_size}, total_points={len(grid_points_xy)})',
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_aspect('equal', adjustable='box')

    # Save figure
    viz_filename = save_path.replace('.npz', '_grid_points.png')
    plt.tight_layout()
    plt.savefig(viz_filename, dpi=300, bbox_inches='tight')
    print(f"Grid point distribution figure saved to: {viz_filename}")
    plt.close()  # Close figure to free memory

    print(f"Starting dataset generation, target samples: {num_samples}")
    print(f"SNR list: {snr_list}")
    print(f"Patch size: {patch_size}x{patch_size}")
    print(f"Velocity range: 0.5 - 1.4 m/s")
    print(f"Grid points: {len(grid_points_xy)}")
    print("=" * 70)

    failed_detections = 0
    failed_exceptions = 0    # exception failure count
    failed_no_detection = 0  # no-detection failure count
    consecutive_failures = 0 # consecutive failure count
    scale_d = 10
    scale_r = 10

    # Progress tracking
    start_time = time.time()
    last_log_time = start_time
    last_log_count = 0

    while len(patches_list) < num_samples:
        # Check total failure limit
        if max_failures is not None and failed_detections >= max_failures:
            print(f"\nWarning: total failure count reached limit ({max_failures}), stopping generation")
            print(f"   Samples generated so far: {len(patches_list)}/{num_samples}")
            break

        # Check consecutive failure count
        if consecutive_failures >= max_consecutive_failures:
            print(f"\nWarning: {consecutive_failures} consecutive failures; possible systematic issue")
            print(f"   Please check SNR settings or system parameters")
            print(f"   Continuing to attempt generation...")
            consecutive_failures = 0  # reset counter and continue

        # Randomly select SNR (weighted or uniform)
        if use_weighted_sampling:
            SNR = np.random.choice(snr_values_for_sampling, p=snr_weights_normalized)
        else:
            SNR = np.random.choice(snr_list)

        # Randomly select a position from the grid points
        target_x, target_y = grid_points_xy[np.random.randint(0, len(grid_points_xy))]

        # Compute geometric parameters
        r1, r2, r_true, sin_AoD, sin_AoA, theta_tx, theta_rx = xy_to_geometry(
            target_x, target_y, base_param.Distance
        )

        # Randomly sample velocity
        v_true = np.random.uniform(0.5, 1.4)  # velocity range 0.5 to 1.4 m/s

        # Create parameter copy
        local_param = copy_attrdict(base_param)

        # Retry mechanism
        trial_success = False
        retry_count = 0
        last_exception = None

        while retry_count <= max_retries and not trial_success:
            # Run sensing trial
            try:
                r_true, v_true, spectrum_2d_high, refined_targets, local_param_used, scale_d, scale_r, detected_targets = \
                    run_sensing_trial_for_dataset(
                        SNR,
                        local_param,
                        constellation,
                        target_x,
                        target_y,
                        v_true,
                        seed=None,  # use random seed
                        scale_d=scale_d,
                        scale_r=scale_r,
                    )

                # Check detection results
                if len(refined_targets) == 0:
                    # Detection failed; retry
                    retry_count += 1
                    if retry_count <= max_retries:
                        # Re-sample position and velocity for more diversity
                        target_x, target_y = grid_points_xy[np.random.randint(0, len(grid_points_xy))]
                        r1, r2, r_true, sin_AoD, sin_AoA, theta_tx, theta_rx = xy_to_geometry(
                            target_x, target_y, base_param.Distance
                        )
                        v_true = np.random.uniform(0.5, 1.4)
                        local_param = copy_attrdict(base_param)
                        continue
                    else:
                        # Retries exhausted
                        failed_no_detection += 1
                        failed_detections += 1
                        consecutive_failures += 1
                        break
                else:
                    # Detection succeeded
                    trial_success = True
                    consecutive_failures = 0  # reset consecutive failure counter

            except Exception as e:
                last_exception = e
                retry_count += 1
                if retry_count <= max_retries:
                    # Re-sample position and velocity for more diversity
                    target_x, target_y = grid_points_xy[np.random.randint(0, len(grid_points_xy))]
                    r1, r2, r_true, sin_AoD, sin_AoA, theta_tx, theta_rx = xy_to_geometry(
                        target_x, target_y, base_param.Distance
                    )
                    v_true = np.random.uniform(0.5, 1.4)
                    local_param = copy_attrdict(base_param)
                    continue
                else:
                    # Retries exhausted
                    failed_exceptions += 1
                    failed_detections += 1
                    consecutive_failures += 1
                    if len(patches_list) % 50 == 0:  # print detailed error every 50 samples
                        print(f"Warning: trial exception (still failing after {max_retries} retries): {e}")
                    break

        # Skip if still failed after retries
        if not trial_success:
            continue

        # If multiple targets detected, use same logic as ISAC_sensing_analysis.py to select best
        if len(refined_targets) > 1:
            # Convert indices to physical range and velocity values
            detected_targets = []
            for tgt in refined_targets:
                v_idx = tgt["doppler_idx_hi"]
                r_idx = tgt["range_idx_hi"]

                r_est = r_idx * local_param_used.c / (local_param_used.N_I * scale_r * local_param_used.delta_f)
                v_est = v_idx * local_param_used.c / (local_param_used.T * local_param_used.M_I_pilot * scale_d * local_param_used.fc)

                detected_targets.append((r_est, v_est))

            # Compute error for each target (using tolerances consistent with ISAC_sensing_analysis.py)
            range_tolerance = 1.0   # 1.0 m
            velocity_tolerance = 0.2  # 0.2 m/s

            valid_targets = []  # targets within tolerance: [(idx, r_est, v_est, error_r, error_v), ...]
            for idx, (r_est, v_est) in enumerate(detected_targets):
                error_r = np.abs(r_est - r_true)
                error_v = np.abs(v_est - v_true)

                # Check if within tolerance (absolute error)
                if error_r <= range_tolerance and error_v <= velocity_tolerance:
                    valid_targets.append((idx, r_est, v_est, error_r, error_v))

            # Select best target (minimum error)
            if len(valid_targets) > 0:
                # Use normalized squared-sum error as selection criterion
                # (consistent with ISAC_sensing_analysis.py)
                best_target = None
                best_error = float('inf')
                best_idx = -1

                for idx, r_est, v_est, error_r, error_v in valid_targets:
                    # Normalized total error for comparison
                    norm_error_r = error_r / r_true if r_true > 0 else float('inf')
                    norm_error_v = error_v / v_true if v_true > 0 else float('inf')
                    total_error = norm_error_r ** 2 + norm_error_v ** 2

                    if total_error < best_error:
                        best_error = total_error
                        best_target = (r_est, v_est, error_r, error_v)
                        best_idx = idx

                # Use best target
                tgt_refined = refined_targets[best_idx]
            else:
                # No target within tolerance: use first target as fallback
                tgt_refined = refined_targets[0]
        else:
            # Only one target: use directly
            tgt_refined = refined_targets[0]

        # Compute normalized offsets
        delta_r_norm, delta_v_norm = compute_normalized_offsets(
            r_true, v_true, tgt_refined, local_param_used, scale_d, scale_r
        )

        # Convert to raw bin offsets for statistics (no filtering applied)
        delta_r_bin = delta_r_norm * LABEL_SCALE
        delta_v_bin = delta_v_norm * LABEL_SCALE

        # Crop and normalize patch
        v_idx_hi = tgt_refined["doppler_idx_hi"]
        r_idx_hi = tgt_refined["range_idx_hi"]

        patch = crop_patch_around_peak(spectrum_2d_high, v_idx_hi, r_idx_hi, patch_size=patch_size)
        patch_norm = normalize_patch(patch)
        patch_energy = np.sum(patch_norm ** 2)
        # Append (expand to (1, H, W))
        patches_list.append(patch_norm[np.newaxis, :, :])
        labels_list.append(np.array([delta_r_norm, delta_v_norm], dtype=np.float32))
        snr_list_data.append(SNR)  # record SNR for this sample (for statistics; not used by model)

        # Display progress (every 10 samples or every 5 seconds)
        current_count = len(patches_list)
        current_time = time.time()
        elapsed_time = current_time - start_time

        if current_count % 10 == 0 or (current_time - last_log_time) >= 5.0:
            progress_pct = (current_count / num_samples) * 100

            # Compute throughput
            samples_per_sec = current_count / elapsed_time if elapsed_time > 0 else 0
            remaining_samples = num_samples - current_count
            estimated_remaining = remaining_samples / samples_per_sec if samples_per_sec > 0 else 0

            # Format time strings
            elapsed_str = f"{int(elapsed_time // 60)}m {int(elapsed_time % 60)}s"
            remaining_str = f"{int(estimated_remaining // 60)}m {int(estimated_remaining % 60)}s" if estimated_remaining > 0 else "computing..."

            success_rate = (current_count / (current_count + failed_detections) * 100) if (current_count + failed_detections) > 0 else 0
            print(f"[Progress] {current_count}/{num_samples} ({progress_pct:.1f}%) | "
                  f"elapsed: {elapsed_str} | estimated remaining: {remaining_str} | "
                  f"speed: {samples_per_sec:.2f} samples/s | "
                  f"failures: {failed_detections} (exception:{failed_exceptions}, no-detection:{failed_no_detection}) | "
                  f"success rate: {success_rate:.1f}% | "
                  f"consecutive failures: {consecutive_failures}")

            last_log_time = current_time
            last_log_count = current_count

    # Stack arrays
    print(f"\nStacking arrays...")
    patches_array = np.stack(patches_list, axis=0)  # shape (N, 1, H, W)
    labels_array = np.stack(labels_list, axis=0)    # shape (N, 2)

    # Basic statistics (raw bin offsets before normalization)
    delta_r_bins = labels_array[:, 0] * LABEL_SCALE
    delta_v_bins = labels_array[:, 1] * LABEL_SCALE

    print(f"\nBasic statistics (raw bin offsets, LABEL_SCALE={LABEL_SCALE}):")
    print(f"Range offset: range=[{np.min(delta_r_bins):.4f}, {np.max(delta_r_bins):.4f}], "
          f"mean={np.mean(delta_r_bins):.4f}, std={np.std(delta_r_bins):.4f}, "
          f"95th percentile={np.percentile(np.abs(delta_r_bins), 95):.4f}")
    print(f"Velocity offset: range=[{np.min(delta_v_bins):.4f}, {np.max(delta_v_bins):.4f}], "
          f"mean={np.mean(delta_v_bins):.4f}, std={np.std(delta_v_bins):.4f}, "
          f"95th percentile={np.percentile(np.abs(delta_v_bins), 95):.4f}")

    # Offset distribution statistics (no filtering on +-1 bin)
    r_within_1bin = np.sum(np.abs(delta_r_bins) <= 1.0) / len(delta_r_bins) * 100
    v_within_1bin = np.sum(np.abs(delta_v_bins) <= 1.0) / len(delta_v_bins) * 100
    r_within_6bin = np.sum(np.abs(delta_r_bins) <= 6.0) / len(delta_r_bins) * 100
    v_within_6bin = np.sum(np.abs(delta_v_bins) <= 6.0) / len(delta_v_bins) * 100

    print(f"\nOffset distribution statistics (LABEL_SCALE={LABEL_SCALE}):")
    print(f"  - Range offset within +-1.0 bins: {r_within_1bin:.2f}%")
    print(f"  - Range offset within +-6.0 bins: {r_within_6bin:.2f}%")
    print(f"  - Velocity offset within +-1.0 bins: {v_within_1bin:.2f}%")
    print(f"  - Velocity offset within +-6.0 bins: {v_within_6bin:.2f}%")

    # SNR distribution statistics
    print(f"\nSNR distribution statistics:")
    snr_array = np.array(snr_list_data)
    unique_snrs_actual = np.unique(snr_array)
    for snr_val in unique_snrs_actual:
        count = np.sum(snr_array == snr_val)
        percentage = count / len(snr_array) * 100
        print(f"  {snr_val} dB: {count} samples ({percentage:.1f}%)")

    if use_weighted_sampling:
        print(f"\nWeighted sampling verification:")
        for snr_val, expected_weight in zip(snr_values_for_sampling, snr_weights_normalized):
            actual_count = np.sum(snr_array == snr_val) if snr_val in unique_snrs_actual else 0
            actual_percentage = actual_count / len(snr_array) * 100
            expected_percentage = expected_weight * 100
            diff = actual_percentage - expected_percentage
            print(f"  {snr_val} dB: expected {expected_percentage:.1f}%, actual {actual_percentage:.1f}%, diff {diff:+.1f}%")

    # Save
    print(f"\nSaving to {save_path}...")
    save_dict = {
        "patches": patches_array.astype(np.float32),
        "labels": labels_array.astype(np.float32),
        "label_scale": np.float32(LABEL_SCALE),
    }

    # Save SNR info: scalar for single-SNR, array for multi-SNR
    unique_snrs = np.unique(snr_list_data)
    if len(unique_snrs) == 1:
        # Single SNR: save as scalar to save space
        save_dict["snr"] = np.float32(unique_snrs[0])
        print(f"  - SNR info: single SNR = {unique_snrs[0]:.1f} dB (saved as scalar)")
    else:
        # Multi-SNR: save complete array
        save_dict["snr"] = np.array(snr_list_data, dtype=np.float32)
        print(f"  - SNR info: multi-SNR (range: [{np.min(snr_list_data):.1f}, {np.max(snr_list_data):.1f}] dB, saved as array)")

    np.savez(save_path, **save_dict)

    print(f"\nDataset generation complete!")
    print(f"  - Total samples: {len(patches_list)}")
    print(f"  - Patches shape: {patches_array.shape}")
    print(f"  - Labels shape: {labels_array.shape}")
    print(f"\nFailure statistics:")
    print(f"  - Total failures: {failed_detections}")
    print(f"    - Exception failures: {failed_exceptions}")
    print(f"    - No-detection failures: {failed_no_detection}")
    total_attempts = len(patches_list) + failed_detections
    if total_attempts > 0:
        success_rate = len(patches_list) / total_attempts * 100
        print(f"  - Detection success rate: {success_rate:.2f}%")
        if success_rate < 80:
            print(f"  Warning: success rate is low; please check SNR settings or system parameters")
    print(f"\nSuggestion: run 'python analyze_dataset.py --dataset {save_path}' for detailed analysis")


def create_default_param():
    """
    Create the default system parameter object.
    Consistent with the param definition in ISAC.py.
    """
    param = AttrDict()
    # Signal parameters
    param.batch_size = 128
    param.c = 3e8
    param.Nt = 1
    param.Nr = 1
    param.M = 256
    param.N = 800
    param.wp = 16
    param.M_QAM = 4
    param.w = int(np.log2(param.M_QAM))
    # Channel parameters
    param.c = 3e8
    param.wavelength = 1550e-9
    param.fc = param.c / param.wavelength
    param.delta_f = 1.25e6
    param.T = 1 / param.delta_f
    param.B = param.delta_f * param.N
    param.da = param.wavelength / 2
    param.eta = 1
    param.theta = 40 * np.pi / 180
    param.Arx = 0.001
    param.M_I = 256
    param.N_I = 8000
    param.num_pilot_symbols = param.M // param.wp
    param.M_I_pilot = param.num_pilot_symbols * 10
    # Coupling and target parameters
    param.Is_coupler = True
    param.Is_single_target = True
    param.Distance = 30  # ensure Distance is set
    # Note: single_target and multi_target are set dynamically in run_sensing_trial_for_dataset
    param.threshold = 3.5e-8
    param.dr = 70
    param.Np = 12500
    param.g = 50
    # Verify all attributes are correctly set
    assert hasattr(param, 'Distance'), "Distance attribute not set correctly"
    return param


if __name__ == "__main__":
    # Create default parameters and constellation
    base_param = create_default_param()
    constellation = np.squeeze(qammod_gray(base_param.M_QAM))

    # Dataset generation configuration:
    # SNR range: 8-20 dB, random sampling
    # No offset filtering; all successfully detected samples are kept
    # LABEL_SCALE=6.0; label range [-1, 1] corresponds to [-6, 6] bins
    # Position: randomly sampled from grid points

    generate_rv_refine_dataset(
        num_samples=4096,  # target sample count
        base_param=base_param,
        constellation=constellation,
        save_path="rv_refine_dataset_8-20dB_4qam_40degree.npz",
        snr_list=[8, 12, 16, 20],  # SNR range 8-20 dB
        snr_weights=None,  # uniform sampling, no weights
        patch_size=64,
        theta_tx_deg=40.0,
        theta_rx_deg=40.0,
        grid_size=15,  # consistent with ISAC_sensing_analysis.py
        # Optional protection parameters (using defaults):
        # max_retries=3,
        # max_failures=None,
        # max_consecutive_failures=20,
    )
