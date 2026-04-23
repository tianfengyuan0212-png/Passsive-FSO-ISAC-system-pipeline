# ISAC-NET: Integrated Sensing and Communication Simulation

A Python simulation framework for an OFDM-based **Integrated Sensing and Communication (ISAC)** system using a bistatic free-space optical (FSO) / RF setup. The system jointly performs multi-target range/velocity estimation and OFDM data communication, with ML-based sub-bin refinement of target parameters.

---

## Project Structure

```
code/
├── final_simu_ISAC_V4.py                          # Core simulation engine
├── BSBL.py                                        # Block Sparse Bayesian Learning (BSBL-FM)
├── rv_refine_data_v2.py                           # Dataset generation for CNN/MLP refinement
├── build_joint_dataset_unresolved_range_velocity.py  # Joint unresolved-target dataset builder
├── train_ml_joint_baseline_unresolved.py          # MLP + CNN training and evaluation
├── evaluate_saved_models_sep_sweep.py             # Evaluate saved models over separation sweep
├── analyze_joint_dataset_unresolved_range_velocity.py # Analyze and visualize dataset statistics
├── deltaR_sweep.py                                # Range-separation sweep (Pd vs Δr/ΔR)
├── deltaV_sweep.py                                # Velocity-separation sweep (Pd vs Δv/ΔV)
├── delay_doppler_phase_errors_10dB.py             # Phase error and NMSE analysis at fixed SNR
├── pretest_near_far_interference_only.py          # Near-vs-far interference pre-test
├── phase_and_HMSE_H_theory.py                     # Theoretical phase/NMSE figure generation
└── phase_and_HMSE_H_theory.py                                    # Figure 6: ML refinement MAE vs SNR plots
```

---

## System Model

- **Waveform**: OFDM with `N = 800` subcarriers, `M = 256` symbols, subcarrier spacing `Δf = 1.25 MHz`
- **Carrier**: λ = 1550 nm (optical), `fc = c/λ ≈ 193 THz`
- **Geometry**: Bistatic; transmitter and receiver separated by `Distance = 30 m`
- **Pilot structure**: First `M/wp` symbols are pilots (`wp = 16`); remaining symbols carry QAM data
- **Modulation**: 4-QAM (configurable)
- **Targets**: Multi-target NLoS paths defined by `(range r, velocity v, transmit angle θ)`

### Processing Pipeline

```
Transmit OFDM → Channel (multi-path + noise) → Pilot-based LS channel estimation
  → NLoS channel isolation → 2D Range-Doppler spectrum (IFFT × FFT)
  → 2D OS-CFAR detection → Coarse target extraction
  → High-res RDM (×10 upsampling) → Refined peak localization
  → [Optional] ML sub-bin refinement (MLP / CNN)
  → BSBL-FM path gain estimation → Channel reconstruction → ML detection (BER/SER)
```

---

## File Descriptions

### `final_simu_ISAC_V4.py` — Core Engine

The central module imported by all other scripts. Contains:

| Function | Description |
|---|---|
| `os_cfar_2d` | 2D OS-CFAR detector on a Range-Doppler Map |
| `extract_targets_from_cfar_new` | Connected-blob extraction with area + energy filtering |
| `refine_targets_on_highres_rdm` | Local peak search on upsampled RDM |
| `channel_matrix` / `channel_matrix_data` | Physics-based OFDM channel generation |
| `estimate_channel_with_pilots_pointwise` | Pointwise-division pilot channel estimation |
| `compute_2d_range_doppler_spectrum` | 2D range-Doppler spectrum (IFFT + FFT) |
| `match_detections_to_truth` | Greedy target-to-truth matching; computes Pd, FDR, TP/FP/FN |
| `compute_cell_level_far` | Radar cell-level false alarm rate |
| `run_one_trial` | Full single-trial simulation returning BER, MAE, NMSE, detection stats |
| `ml_detector` | Maximum-likelihood symbol detector |

Running this file directly (`__main__`) performs a Monte Carlo SNR sweep and saves results to a `.npz` file.

### `BSBL.py` — Sparse Recovery

Implements the **Modified BSBL-FM (Block Sparse Bayesian Learning with Fast Marginalization)** algorithm for estimating complex path gains from pilot observations. Used after target detection to reconstruct the channel for data decoding.

### `rv_refine_data_v2.py` — Dataset Generation

Generates `.npz` datasets for training the ML refinement model. For each sample:
1. Randomly samples a single target position from a triangular grid
2. Runs the full sensing pipeline to obtain a high-resolution RDM patch (64×64)
3. Computes the normalized sub-bin offset `(Δr, Δv)` as the regression label

Key parameters in `__main__`:
```python
snr_list = [8, 12, 16, 20]   # dB
patch_size = 64
num_samples = 4096
```

### `build_joint_dataset_unresolved_range_velocity.py` — Joint Dataset Builder

Builds datasets for the **unresolved** (closely-spaced) two-target scenario. Records coarse, quadratic, and ground-truth values for both range and velocity tasks across multiple SNRs and separation ratios.

### `train_ml_joint_baseline_unresolved.py` — ML Training

Trains two models on a joint multi-SNR dataset:
- **MLPFeat**: 3-layer MLP operating on a 2-feature vector (coarse estimate + optional SNR)
- **PatchCNNWithSNR**: 2-layer CNN operating on a 64×64 RDM patch + optional SNR scalar

```bash
python train_ml_joint_baseline_unresolved.py \
    --dataset dataset_unresolved_range_sepR1_sepV0_snr12_15_20.npz \
    --task range \
    --epochs 20 \
    --use-snr
```

Saved checkpoints: `joint_ml_range_mlp.pt`, `joint_ml_range_cnn.pt`

### `evaluate_saved_models_sep_sweep.py` — Model Evaluation

Loads saved `.pt` model checkpoints and evaluates MAE and win-rate against the quadratic baseline across a range of separation values and SNR levels.

### `analyze_joint_dataset_unresolved_range_velocity.py` — Dataset Analysis

Analyzes a `.npz` dataset file, reporting:
- Overall baseline error statistics (coarse vs. quadratic)
- Per-SNR grouped summary tables
- Saved CSV and plots

```bash
python analyze_joint_dataset_unresolved_range_velocity.py \
    --input dataset_unresolved_range_sepR1_sepV0_snr12_15_20.npz
```

### `deltaR_sweep.py` / `deltaV_sweep.py` — Resolution Sweeps

Evaluate the system's ability to resolve closely-spaced targets:

- **`deltaR_sweep.py`**: Sweeps `Δr/ΔR` (normalized range separation) for two targets with fixed velocities; reports Pd, FAR, FDR, BER, MAE, MSE.
- **`deltaV_sweep.py`**: Sweeps `Δv/ΔV` (normalized velocity separation) for two targets with fixed ranges.

### `delay_doppler_phase_errors_10dB.py`

At a fixed SNR (12 dB), records per-target delay error, Doppler error, delay/Doppler phase errors, and channel NMSE for both the **refine** and **no-refine** pipelines. Also prints the phase-wrap threshold values.

### `pretest_near_far_interference_only.py` — Near-vs-Far Pre-test

Compares quadratic refinement quality under **near** vs. **far** interference (varying the interferer's separation from the main target). Runs paired sampling so both cases share the same main-target realization. Outputs:
- Summary `.txt` with MAE and gain statistics
- Patch comparison figures and gain boxplot/histogram

###  `phase_and_HMSE_H_theory.py` — Figures

Publication-quality figure scripts. `phase_and_HMSE_H_theory.py` produces the ML refinement MAE and error-reduction bar chart.

---

## Dependencies

| Package | Purpose |
|---|---|
| `numpy` | Array operations, FFT, statistics |
| `scipy` | Connected-component labeling (`scipy.ndimage`), `.mat` export |
| `matplotlib` | Plotting and figure export |
| `torch` | MLP/CNN training and inference |
| `BSBL` (local) | Block Sparse Bayesian Learning |
| `ISAC_sensing_analysis` (local) | Geometry utilities (`xy_to_geometry`, `generate_triangle_grid`) |

Install standard packages:
```bash
pip install numpy scipy matplotlib torch
```

---

## Quick Start

### 1. Run the main Monte Carlo simulation
```bash
python final_simu_ISAC_V4.py
# Output: model_pipeline_4QAM_2targets_50MC_40degree.npz
```

### 2. Generate a refinement training dataset
```bash
python rv_refine_data_v2.py
# Output: rv_refine_dataset_8-20dB_4qam_40degree.npz
```

### 3. Build a joint unresolved dataset and train models
```bash
python build_joint_dataset_unresolved_range_velocity.py
python train_ml_joint_baseline_unresolved.py --dataset <output.npz> --task range
python train_ml_joint_baseline_unresolved.py --dataset <output.npz> --task velocity
```

### 4. Sweep range/velocity resolution
```bash
python deltaR_sweep.py
python deltaV_sweep.py
```

### 5. Run near-vs-far interference pre-test
```bash
python pretest_near_far_interference_only.py
```

---

## Key System Parameters

| Parameter | Value | Description |
|---|---|---|
| `N` | 800 | Number of subcarriers |
| `M` | 256 | Number of OFDM symbols |
| `Δf` | 1.25 MHz | Subcarrier spacing |
| `λ` | 1550 nm | Carrier wavelength |
| `Distance` | 30 m | Tx–Rx separation |
| `M_QAM` | 4 | QAM order |
| `N_I` | 8000 | IDFT size (range resolution grid) |
| `M_I_pilot` | 160 | FFT size for velocity (pilot symbols × 10) |
| `scale_d/r` | 10 | High-resolution upsampling factor |
| `patch_size` | 64 | RDM patch size for ML input |
| `LABEL_SCALE` | 6.0 | Sub-bin label normalization factor |

**Range resolution**: `ΔR = c / (N · Δf) ≈ 0.375 m`

**Velocity resolution**: `ΔV = c / (T · M_pilot · fc)` where `T = 1/Δf`
