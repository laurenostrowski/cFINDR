<h2 align='center'>cFINDR: continuous Flow-field Inference from Neural Data using Deep Recurrent Networks</h2>

This repository contains a modified version of [FINDR](https://github.com/Brody-Lab/findr) adapted for **continuous neural signals** (e.g. sEEG, ECoG, M/EEG) rather than spike trains. It was developed on log high-gamma power envelopes from multi-site sEEG. The core architecture — separating task-relevant dynamics from noise and learning a governing differential equation — is preserved, but the observation model has been replaced with a Gaussian likelihood.

## Key modifications

| Component | Original FINDR | This version |
|---|---|---|
| Input signal | Spike counts (integer) | Continuous signal, e.g. log high-gamma power (float) |
| Observation model | Poisson likelihood | Gaussian likelihood |
| Per-channel noise | — | Learned variance σ² per channel |
| Reconstruction loss (negative log-likelihood) | λ − *x* log λ | (*x* − μ)² / 2σ² + log σ |
| Readout offset | Fitted per-neuron firing-rate baseline | Learned per-channel bias |
| Channel selection | — | Learned per-channel gates on the readout, with L1 sparsity |

### Details

**Gaussian observation model.** The Poisson model assumes non-negative integer observations with variance equal to the mean, which is inappropriate for log-transformed power signals. The replacement Gaussian likelihood treats each time-bin observation as a noisy readout of the latent state, with additive Gaussian noise of learned variance.

**Per-channel variance (σ²).** Signal-to-noise ratio varies substantially across recording channels. A scalar σ² is learned independently for each channel during training, allowing the model to down-weight noisy channels without discarding them. σ² assumes z-scored input.

**Channel gates.** Each channel's reconstructed output is multiplied by a learned gate in (0, 1), with an L1 penalty (`--lambda_sparse`) that pushes gates toward 0, so channels whose reconstruction does not benefit from the latents can be switched off.

**Reconstruction loss.** The training objective replaces the Poisson log-likelihood with the Gaussian negative log-likelihood:

```
L_recon = Σ_i [ (x_i − μ_i)² / (2σ_i²) + log σ_i ]
```

up to a constant, where the sum is over channels *i*, *x_i* is the observed signal, μ_i is the model's reconstructed output, and σ_i is the learned per-channel standard deviation.

---

## Background

Neural populations coordinate across large groups to perform tasks. FINDR's central premise is that the brain's underlying algorithm can be expressed as a differential equation over population activity. The method:

1. Separates task-relevant brain activity from task-irrelevant variability.
2. Learns the most likely differential equation consistent with the task-relevant dynamics.

This version extends that framework to continuous-valued, multi-channel recordings such as sEEG, ECoG and M/EEG.

---

## Installation

```bash
git clone https://github.com/laurenostrowski/cFINDR.git
conda create --name findr python=3.12
conda activate findr
cd cFINDR
pip install -e .
```

This installs the CPU version of JAX. To train on an NVIDIA GPU (Linux), also run:

```bash
pip install "jax[cuda12]==0.6.0"
```

---

## Data format

Data must be stored as an `.npz` file with the following fields:

| Field | Shape | Description |
|---|---|---|
| `spikes` | trials × time × channels | Continuous neural signal per time bin |
| `externalinputs` | trials × time × input_dim | Stimulus or task inputs (float or int) |
| `lengths` | trials | Trial duration in time bins |
| `condition_labels` *(optional)* | trials | Integer condition label per trial. If present, cross-validation folds are stratified by it, and it is required for `--balance_conditions` |

> **Note:** The `spikes` field is not renamed from the original FINDR, but holds the continuous signal. Each channel should be approximately Gaussian and z-scored (or otherwise normalized) across the session before input. For M/EEG and ECoG high gamma, this is typically the log of the analytic amplitude in the high gamma band.

---

## Training

```bash
conda activate findr
python main.py --datapath=$datafilepath --workdir=$analysispath --bin_width=$binwidth
```

`$datafilepath` — path to the `.npz` data file  
`$analysispath` — directory where trained model parameters are saved  
`$binwidth` — time bin width of the data in seconds

`main.py` runs in one of three modes:

1. **Architecture search** (no `--learning_rate`): Optuna search (30 trials of 1500 epochs) over learning rate, network sizes and latent dimensionality, with channel gating disabled, followed by a 3000-epoch fit with the best parameters.
2. **Gate sparsity search** (`--learning_rate`, `--feature_size`, `--net_size`, `--latent_size` and `--search_sparse`): Optuna search (30 trials of 1500 epochs) over `--lambda_sparse`, with the architecture fixed, followed by a 3000-epoch fit with the best value.
3. **Single fit** (architecture flags without `--search_sparse`): one fit of `--num_epochs` epochs on fold `--k_cv`, with channel gating enabled.

Search modes use fold 1 of the 5-fold split. The checkpoint keeps the model state with the lowest validation loss after KL annealing.

Other options:

| Flag | Default | Description |
|---|---|---|
| `--num_epochs` | 400 | Training epochs (single fit) |
| `--k_cv` | 1 | Cross-validation fold to train, 1–5 (single fit) |
| `--seed` | 0 | Random seed for model initialization and, with `--balance_conditions`, trial subsampling (single fit) |
| `--lambda_sparse` | 1e-4 | L1 weight on the channel gates (single fit) |
| `--anneal_epochs` | 200 | Epochs for the KL weight to reach 99% of its final value |
| `--tau` | 0.2 | Latent time constant in seconds; the Euler step is `bin_width / tau` (original FINDR: 0.1) |
| `--posterior_input_mask` | all on | Comma-separated multipliers on the external inputs seen by the encoder and posterior (e.g. `0,0,1,1` withholds inputs 0 and 1); the prior flow always receives all inputs |
| `--balance_conditions` | off | Train on a random subset with equal trial counts per condition (requires `condition_labels`) |
| `--beta` | 4.0 | Weight of the KL term between posterior and prior drifts |
| `--l2_prior`, `--l2_posterior`, `--l2_encoder`, `--l2_readout` | 3.0, 3.0, 0.1, 0.1 | Per-module L2 penalties on weight matrices |

The defaults for `--beta` and the L2 penalties were chosen for sEEG high gamma and may need re-tuning for other signals.

Training typically takes a few hours on a single A100 GPU.

---

## Experimental code

`experimental/` contains a supervised variant (fixed temporal windows with a centroid distance loss) written for a specific bilingual speech production paradigm. It assumes that paradigm's trial events, binary labels and sampling rate, and is not intended for general use. See `experimental/README.md`.

---

## Citation

If you use this modified version, please also cite the original FINDR paper:

Kim, T.D., Luo, T.Z., Can, T., Krishnamurthy, K., Pillow, J.W., Brody, C.D. (2025). Flow-field inference from neural data using deep recurrent networks. *Proceedings of the 42nd International Conference on Machine Learning (ICML)*.

```bibtex
@article{kim2025findr,
    author    = {Timothy Doyeon Kim and Thomas Zhihao Luo and Tankut Can and
                 Kamesh Krishnamurthy and Jonathan W. Pillow and Carlos D. Brody},
    title     = {Flow-field inference from neural data using deep recurrent networks},
    year      = {2025},
    journal   = {Proceedings of the 42nd International Conference on Machine Learning (ICML)}
}
```
