import numpy as np


def bsbl_fm_prior(PHI, y, blk_start_loc, LearnLambda, prior_non_zero_blks=None,
                  learn_type=0, epsilon=1e-4, sigma2_scale=None,
                  max_iters=1000, verbose=False):
    """
    Modified BSBL-FM algorithm with prior knowledge of non-zero blocks.

    Parameters
    ----------
    PHI : np.ndarray, shape (N, M)
        Projection matrix.
    y : np.ndarray, shape (N, T)
        Measurement vector(s).
    blk_start_loc : sequence of int, length p
        0-based start index of each block.
    LearnLambda : int {0,1,2}
        Lambda learning mode (0=none, 1=medium SNR, 2=high SNR).
    prior_non_zero_blks : sequence of int, optional
        Indices (0-based) of blocks known a priori non-zero.
    learn_type : int {0,1,2}
        0: ignore intra-block correlation;
        1: exploit individual intra-block correlation;
        2: unified intra-block correlation.
    epsilon : float
        Convergence threshold.
    sigma2_scale : float, optional
        Factor to scale sigma2 relative to mean(std(y))**2.
    max_iters : int
        Maximum number of iterations.
    verbose : bool
        Print debug information.

    Returns
    -------
    result : dict
        'x'          : Estimated signal, shape (M, T)
        'gamma_used' : List of selected block indices
        'gamma_est'  : Gamma values for all blocks
        'B'          : Final block correlation matrices (list of arrays)
        'count'      : Number of iterations performed
        'lambda'     : Final sigma2
    """
    # Ensure y is 2D
    y = np.atleast_2d(y)
    if y.shape[0] != PHI.shape[0]:
        raise ValueError("PHI and y must have the same number of rows")

    # Initialize parameters
    eta = epsilon
    learnType = learn_type
    max_it = max_iters

    # Scale y
    scl = np.max(np.std(y, axis=0))
    if scl < 0.4 or scl > 1.0:
        y = y / scl * 0.4
    N, M = PHI.shape
    _, T = y.shape

    # Sigma2 selection
    stdy2 = np.mean(np.std(y, axis=0))**2
    if LearnLambda == 0:
        sigma2 = 1e-6
    elif LearnLambda == 2:
        sigma2 = 1e-2 * stdy2
    elif LearnLambda == 1:
        sigma2 = 1e-1 * stdy2
    else:
        sigma2 = 1e-3 * stdy2
    if sigma2_scale is not None:
        sigma2 = sigma2_scale * stdy2
    beta = 1.0 / sigma2

    # Blocks: compute lengths
    p = len(blk_start_loc)
    blk_start = list(blk_start_loc)
    blk_lens = [blk_start[i+1] - blk_start[i] for i in range(p-1)]
    blk_lens.append(M - blk_start[-1])
    blk_lens = np.array(blk_lens, dtype=int)
    max_len = np.max(blk_lens)
    equal_size = np.all(blk_lens == max_len)
    if max_len == 1:
        learnType = 0

    # Precompute Phi segments, S, Q
    Phi_list = []
    S = []
    Q = []
    current_segs = []
    for k in range(p):
        start = blk_start[k]
        length = blk_lens[k]
        seg = np.arange(start, start + length)
        current_segs.append(seg)
        Phi_k = PHI[:, seg]
        Phi_list.append(Phi_k)
        S.append(beta * (Phi_k.conj().T @ Phi_k))
        Q.append(beta * (Phi_k.conj().T @ y))

    # Initialize A, theta
    A = [None] * p
    Am = [None] * p
    theta = np.zeros(p)
    temp1 = S[266]
    temp2 = Q[266]
    # Prior-based initialization if provided
    if prior_non_zero_blks is not None and len(prior_non_zero_blks) > 0:
        # Validate indices
        if any((np.array(prior_non_zero_blks) < 0) | (np.array(prior_non_zero_blks) >= p)):
            raise ValueError(f"Prior non-zero block indices must be between 0 and {p-1}")
        # Compute theta only for prior blocks
        for k in range(p):
            if k in prior_non_zero_blks:
                tmp = np.linalg.solve(S[k], Q[k] @ Q[k].conj().T - S[k])
                Ak = np.linalg.solve(S[k], tmp)

                theta[k] = np.real(np.trace(Ak)) / blk_lens[k]
                A[k] = np.eye(blk_lens[k]) * theta[k]

            else:
                theta[k] = 0.0
                A[k] = np.zeros((blk_lens[k], blk_lens[k]))
        # Ensure at least one positive theta
        ml = np.full(p, np.inf)
        valid = [k for k in prior_non_zero_blks if theta[k] > 0]

        if not valid:
            if verbose: print("Warning: No positive theta in prior blocks, forcing first block")
            k0 = prior_non_zero_blks[0]
            theta[k0] = 1e-6
            A[k0] = np.eye(blk_lens[k0]) * theta[k0]
            valid = [k0]

        for k in valid:
            ml[k] = _cost(A[k], S[k], Q[k])

    else:
        # Original initialization (no prior)
        ml = np.full(p, np.inf)
        for k in range(p):
            tmp = np.linalg.solve(S[k], Q[k] @ Q[k].conj().T - S[k])
            Ak = np.linalg.solve(S[k], tmp)

            theta[k] = np.real(np.trace(Ak)) / blk_lens[k]
            A[k] = np.eye(blk_lens[k]) * theta[k]
            if theta[k] > 0:
                ml[k] = _cost(A[k], S[k], Q[k])

    # Select first block
    idx = int(np.argmin(ml))
    gamma = [theta[idx]]
    Am[idx] = A[idx].copy()
    if verbose: print(f"ADD, idx={idx}, GAMMA_OP={gamma[0]}")

    # Update Sigma, Mu, Phiu, S, Q
    Sigma_ii = np.linalg.solve(np.linalg.inv(Am[idx]) + S[idx], np.eye(blk_lens[idx]))
    Sig = Sigma_ii.copy()
    Mu = Sigma_ii @ Q[idx]
    Phiu = Phi_list[idx]
    for k in range(p):
        Phi_k = Phi_list[k]
        Sig_phi = Phiu @ Sigma_ii @ Phiu.conj().T
        S[k] = S[k] - beta**2 * (Phi_k.conj().T @ Sig_phi @ Phi_k)
        Q[k] = Q[k] - beta * (Phi_k.conj().T @ (Phiu @ Mu))

    # Iterative update
    ML = []
    index_list = [idx]
    for count in range(1, max_it + 1):
        # 1. build local segments for active blocks
        localSeg = []
        ptr = 0
        for k in index_list:
            Lk = blk_lens[k]
            localSeg.append(np.arange(ptr, ptr + Lk))
            ptr += Lk

        # 2. learnType==2: estimate unified B
        if learnType == 2:
            r_vals = []
            for i, k in enumerate(index_list):
                seg = localSeg[i]
                Sig_ii = Sig[np.ix_(seg, seg)]
                Mu_i = Mu[seg]
                _, r_i = learnB(Sig_ii, Mu_i, gamma[i])
                r_vals.append(r_i)
            r_hat = np.mean(r_vals)
            BT = genB(r_hat, max_len)

        # 3. compute s, q and update A, theta for each block
        s = [None]*p
        q = [None]*p
        for k in range(p):
            if k in index_list:
                invDen = np.linalg.inv(np.eye(blk_lens[k]) - S[k] @ Am[k])
                s[k] = invDen @ S[k]
                q[k] = invDen @ Q[k]
            else:
                s[k] = S[k].copy()
                q[k] = Q[k].copy()

            if prior_non_zero_blks is None or k in prior_non_zero_blks:
                tmp = np.linalg.solve(S[k], Q[k] @ Q[k].conj().T - S[k])
                Ak = np.linalg.solve(S[k], tmp)

                theta[k] = np.real(np.trace(Ak)) / blk_lens[k]
                if learnType == 0:
                    A[k] = np.eye(blk_lens[k]) * theta[k]
                elif learnType == 1:
                    rr = np.mean(np.diag(Ak, 1)) / np.mean(np.diag(Ak))
                    if abs(rr) > 0.95:
                        rr = 0.95 * np.sign(rr)
                    Bc = genB(rr, blk_lens[k])
                    A[k] = Bc * theta[k]
                else:  # learnType == 2
                    if equal_size:
                        Bc = BT
                    else:
                        Bc = genB(r_hat, blk_lens[k])
                    A[k] = Bc * theta[k]
            else:
                theta[k] = 0.0
                A[k] = np.zeros((blk_lens[k], blk_lens[k]))

        # 4. form candidate sets and compute ml
        ml = np.full(p, np.inf)
        if prior_non_zero_blks is None:
            ig0 = np.where(theta > 0)[0].tolist()
        else:
            ig0 = list(set(prior_non_zero_blks) & set(np.where(theta > 0)[0]))
            if (len(ig0) == 0) and (prior_non_zero_blks is not None) and (len(prior_non_zero_blks) > 0):
                if verbose: print("Warning: No positive theta in prior blocks, forcing first block")
                k0 = prior_non_zero_blks[0]
                theta[k0] = 1e-6
                A[k0] = np.eye(blk_lens[k0]) * theta[k0]
                ig0 = [k0]

        # re-estimate
        ire = [k for k in ig0 if k in index_list]
        for k in ire:
            cost_new = _cost(A[k], s[k], q[k])
            cost_old = _cost(Am[k], s[k], q[k])
            ml[k] = cost_new - cost_old
        # add
        iad = list(set(ig0) - set(ire))
        for k in iad:
            ml[k] = _cost(A[k], s[k], q[k])
        # delete
        is0 = list(set(range(p)) - set(ig0))
        if prior_non_zero_blks is not None:
            is0 = [k for k in is0 if k not in prior_non_zero_blks]
        ide = [k for k in is0 if k in index_list]
        for k in ide:
            ml[k] = -_cost(Am[k], s[k], q[k])

        # select best
        ml_val = np.min(ml)
        idx = int(np.argmin(ml))
        ML.append(ml_val)

        # check convergence
        if ml_val >= 0:
            break
        if count > 2 and abs(ML[-1] - ML[-2]) < abs(ML[-1] - ML[0]) * eta:
            break

        # 5. update based on idx
        if idx in index_list:
            pos = index_list.index(idx)
            # re-estimate or delete
            if theta[idx] > 0:
                # RE-estimate
                seg = localSeg[pos]
                Sig_j = Sig[:, seg]
                Sig_jj = Sig[np.ix_(seg, seg)]
                gamma_new = theta[idx]
                # update Sig, Mu
                ki = Sig_j @ np.linalg.inv(Sig_jj + Am[idx] @ np.linalg.inv(Am[idx] - A[idx]) @ A[idx]) @ Sig_j.conj().T
                Sig = Sig - ki
                Mu = Mu - beta * (ki @ (Phiu.conj().T @ y))
                PKP = Phiu @ ki @ Phiu.conj().T
                for k2 in range(p):
                    Phi_m = Phi_list[k2]
                    PPKP = Phi_m.conj().T @ PKP
                    S[k2] = S[k2] + beta ** 2 * (PPKP @ Phi_m)
                    Q[k2] = Q[k2] + beta ** 2 * (PPKP @ y)

                Am[idx] = A[idx].copy()
                gamma[pos] = gamma_new
            else:
                # DELETE
                if len(index_list) == 1:
                    break
                seg = localSeg[pos]
                Sig_j = Sig[:, seg]
                Sig_jj = Sig[np.ix_(seg, seg)]
                ki = Sig_j @ np.linalg.inv(Sig_jj) @  Sig_j.conj().T
                Sig = Sig - ki
                Mu = Mu - beta * (ki @ (Phiu.conj().T @ y))
                PKP = Phiu @ ki @ Phiu.conj().T
                for k2 in range(p):
                    Phi_m = Phi_list[k2]
                    PPKP = Phi_m.conj().T @ PKP
                    S[k2] = S[k2] + beta ** 2 * (PPKP @ Phi_m)
                    Q[k2] = Q[k2] + beta ** 2 * (PPKP @ y)

                # remove block
                del index_list[pos]
                Mu = np.delete(Mu, seg, axis=0)
                Sig = np.delete(np.delete(Sig, seg, axis=0), seg, axis=1)
                Phiu = np.delete(Phiu, seg, axis=1)
                gamma.pop(pos)
                Am[idx] = None
        else:
            if theta[idx] <= 0:
                break
            # ADD
            Phi_j = Phi_list[idx]
            Sigma_ii = np.linalg.solve(np.eye(blk_lens[idx]) + A[idx] @ S[idx], A[idx])
            mu_i = Sigma_ii @ Q[idx]
            SPP = Sig @ Phiu.conj().T @ Phi_j
            Sigma_11 = Sig + beta**2 * (SPP @ Sigma_ii @ SPP.conj().T)
            Sigma_12 = -beta * (SPP @ Sigma_ii)
            Sigma_21 = Sigma_12.conj().T
            mu_1 = Mu - beta * (SPP @ mu_i)
            e_i = Phi_j - beta * (Phiu @ SPP)
            ESE = e_i @ Sigma_ii @ e_i.conj().T
            for k2 in range(p):
                Phi_m = Phi_list[k2]
                S[k2] = S[k2] - beta ** 2 * (Phi_m.conj().T @ ESE @ Phi_m)
                Q[k2] = Q[k2] - beta * (Phi_m.conj().T @ e_i @ mu_i)
            Sig = np.block([[Sigma_11, Sigma_12], [Sigma_21, Sigma_ii]])
            Mu = np.concatenate([mu_1, mu_i], axis=0)
            Phiu = np.hstack([Phiu, Phi_j])
            index_list.append(idx)
            gamma.append(theta[idx])
            Am[idx] = A[idx].copy()

    # format output x
    weights = np.zeros((M, T), dtype=np.complex128)
    full_seg = np.concatenate([current_segs[k] for k in index_list])
    weights[full_seg, :] = Mu
    if scl < 0.4 or scl > 1.0:
        x = weights * scl / 0.4
    else:
        x = weights

    return {
        'x': x,
        'gamma_used': index_list,
        'gamma_est': np.array(gamma),
        'B': A,
        'count': count,
        'lambda': sigma2
    }


def _cost(Ak, Sk, Qk):
    L = Ak.shape[0]
    tmp = np.eye(L) + Ak @ Sk
    term =  Qk.conj().T @ np.linalg.solve(tmp, Ak @ Qk)  # shape: (T, T)

    # Compatible with MMV: if T>1, sum over T
    if term.shape[0] == 1:  # SMV
        trace_term = np.real(term[0, 0])
    else:  # MMV
        trace_term = np.sum(np.real(np.diag(term)))

    return np.log(np.abs(np.linalg.det(tmp))) - trace_term


def genB(r, length):
    idx = np.arange(length)
    return r ** np.abs(idx[:, None] - idx[None, :])


def learnB(Sig, Mu, gamma_val):
    B = (Sig + np.outer(Mu, Mu.conj())) / gamma_val
    r = np.mean(np.diag(B, k=1)) / np.mean(np.diag(B))
    if abs(r) >= 0.95:
        r = 0.95 * np.sign(r)
    return genB(r, len(Mu)), r


def temporal_smooth(a, b, _, length):
    A1 = b * np.eye(length)
    A2 = a * b * np.vstack([np.zeros((1, length)), np.eye(length - 1)])
    Bc = A1 + A2
    return Bc @ Bc.conj().T



# Example usage and test function
def test_bsbl_fm_corrected():
    """Corrected test function for BSBL-FM algorithm"""
    np.random.seed(42)

    print("CORRECTED BSBL-FM TEST")
    print("-" * 40)

    # Create test data with uniform block structure
    M, N = 100, 100
    block_size = 10  # Uniform block size
    blk_start_loc = np.arange(0, N, block_size)  # [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    num_blocks = len(blk_start_loc)

    print(f"Signal length: {N}")
    print(f"Number of measurements: {M}")
    print(f"Block size: {block_size}")
    print(f"Number of blocks: {num_blocks}")
    print(f"Block start locations: {blk_start_loc}")

    # Create normalized sensing matrix
    PHI = np.random.randn(M, N)
    PHI = PHI / np.linalg.norm(PHI, axis=0, keepdims=True)  # Normalize columns

    # Create block sparse signal with COMPLETE blocks
    x_true = np.zeros((N, 1))

    true_nonzero_blocks = [0, 2]  # First and third blocks are non-zero

    # Fill COMPLETE blocks (not just partial)
    for block_idx in true_nonzero_blocks:
        start_idx = blk_start_loc[block_idx]
        end_idx = start_idx + block_size
        x_true[start_idx:end_idx] = np.random.randn(block_size, 1)

    print(f"True non-zero blocks: {true_nonzero_blocks}")
    print(f"Non-zero block ranges: {[(blk_start_loc[i], blk_start_loc[i] + block_size) for i in true_nonzero_blocks]}")

    # Generate measurements with appropriate noise level
    y_clean = PHI @ x_true
    noise_std = 0.1 * np.std(y_clean)  # 10% noise relative to signal
    y = y_clean + noise_std * np.random.randn(M, 1)

    snr_db = 20 * np.log10(np.std(y_clean) / noise_std)
    print(f"SNR: {snr_db:.2f} dB")

    # Test without prior knowledge
    print("\nTesting without prior knowledge...")
    result1 = bsbl_fm_prior(PHI, y_clean, blk_start_loc, LearnLambda=0)
    print(f"Recovery error (no prior): {np.linalg.norm(result1['x'] - x_true):.6f}")
    temp1 = result1['x']
    # Test with prior knowledge
    print("\nTesting with prior knowledge...")
    prior_blocks = np.array(true_nonzero_blocks)  # Use correct prior knowledge
    result2 = bsbl_fm_prior(PHI, y_clean, blk_start_loc, LearnLambda=0,
                            prior_non_zero_blks=prior_blocks)
    temp2 = result2['x']
    print(f"Recovery error (with prior): {np.linalg.norm(result2['x'] - x_true):.6f}")
    mse_fm1 = (np.linalg.norm(x_true - result1['x'], 'fro') / np.linalg.norm(x_true, 'fro')) ** 2
    mse_fm2 = (np.linalg.norm(x_true - result2['x'], 'fro') / np.linalg.norm(x_true, 'fro')) ** 2

    return result1, result2


if __name__ == "__main__":
    test_bsbl_fm_corrected()