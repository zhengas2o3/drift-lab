"""drift-lab: zero-dependency distribution drift detection."""
from .core import (compare_numeric, compare_categorical, ks_statistic, psi_numeric,
                   jensen_shannon, wasserstein1, total_variation)
__all__=["compare_numeric","compare_categorical","ks_statistic","psi_numeric",
         "jensen_shannon","wasserstein1","total_variation"]
__version__="0.1.0"
