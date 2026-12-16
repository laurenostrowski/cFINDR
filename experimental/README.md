# Experimental: supervised cFINDR (paradigm-specific)

The code in this folder was written for one experiment: cued picture naming in bilingual (Dutch–English) speakers recorded with sEEG. It is **not** a general-purpose extension of cFINDR. It assumes that paradigm's trial structure, labels and sampling rate. It is included for transparency and reproducibility. To apply it to other data, you would need to adapt it as described below.

For general continuous M/EEG data, use `main.py` in the repository root.

## What it adds

`FINDR_Supervised` (`models_supervised.py`) extends cFINDR with a classification pathway that has no learnable parameters:

1. **Fixed Gaussian temporal windows.** Each of the L latent dimensions is paired with a fixed Gaussian window. The windows tile the epoch from the language cue to `frac_hi` (default 1.2, i.e. 20% past speech onset). Time is normalized per trial so that 0 is image onset and 1 is speech onset. Each dimension is summarized as its window-weighted temporal average.
2. **Centroid distance loss.** On each epoch after KL annealing, the training set is split into support and query trials. Class centroids are computed from support trials, and query trials incur a softmax loss over negative squared distances to the centroids.
3. **Channel gating on the encoder input**, not on the readout as in the root model. This lets both the reconstruction and classification losses drive gate selection.

## Paradigm-specific assumptions

| Assumption | Location |
|---|---|
| `event_samples` field, shape trials × 4, ordered `[language cue, image onset, speech onset, speech offset]` (in bins) | `models_supervised.py`, `train_supervised.py` |
| Temporal normalization anchored to image onset (0) and speech onset (1) | `models_supervised.py` |
| Exactly two classes, labels 0 and 1 (`mu_0`, `mu_1`) | `train_supervised.py` |
| Labels from `language_labels`; if absent, read from `externalinputs[:, length // 2, 0]` | `train_supervised.py` |
| External inputs exclude the language one-hot | `models_supervised.py` |
| 128 Hz sampling rate (hard-coded for logging window positions in seconds; `alpha = 0.039` = 7.8 ms / 200 ms) | `train_supervised.py`, `main_supervised.py` |
| Class counts logged as "Dutch" / "English" | `train_supervised.py` |

## Data format

Same fields as the root model (see the main README), plus:

| Field | Shape | Description |
|---|---|---|
| `language_labels` | trials | Binary condition label (0 or 1) |
| `event_samples` | trials × 4 | Event times in bins: language cue, image onset, speech onset, speech offset |

## Known differences from the root model

- The L2 mask matches `non_task_related_gru`, which is not a parameter of this model. All weights therefore receive only the 1e-7 fallback penalty. The root `train.py` uses per-module L2 instead.
- The `sampling_rate` attribute of `FINDR_Supervised` is not used.
- No language-balanced subsampling, and `--seed` is not exposed (the model is initialized with `PRNGKey(1)`).

## Usage

Run from the repository root:

```bash
python experimental/main_supervised.py --datapath=data.npz --workdir=checkpoints/supervised \
  --learning_rate=0.005 --feature_size=50 --net_size=100 --latent_size=8 \
  --lambda_class=10 --overlap_frac=0.5 --frac_hi=1.2
```
