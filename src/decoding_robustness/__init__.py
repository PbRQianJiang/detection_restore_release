"""Minimal code for decoding-robustness experiments."""

from .conditions import TABLE2_CONDITIONS, TRESTORE_CONDITION_WEIGHTS
from .evaluation import macro_auc_by_group, pooled_auc
from .fast_detect_gpt import analytic_sampling_discrepancy
from .trestore import Trestore, surface_features

__all__ = [
    "TABLE2_CONDITIONS",
    "TRESTORE_CONDITION_WEIGHTS",
    "Trestore",
    "analytic_sampling_discrepancy",
    "macro_auc_by_group",
    "pooled_auc",
    "surface_features",
]
