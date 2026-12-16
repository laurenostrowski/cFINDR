# Utilities adapted from the original FINDR (https://github.com/Brody-Lab/findr). The spike-train utilities
# (causal smoothing, PSTHs and the fitted firing-rate baseline) are not used with continuous data and were removed.
from jax import numpy as jnp
from typing import Any

Array = Any

def mask_sequences(sequence_batch: Array, lengths: Array) -> Array:
  """Sets positions beyond the length of each sequence to 0."""
  return sequence_batch * (
    lengths[:, None] > jnp.arange(sequence_batch.shape[1])[None])
