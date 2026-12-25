"""Funciones de pérdida probabilísticas basadas en CRPS para precipitación."""

from precipscaler.losses.crps import (
    MultiscaleTrajectoryCRPSLoss,
    almost_fair_crps,
    log1p_precip,
)

__all__ = [
    "MultiscaleTrajectoryCRPSLoss",
    "almost_fair_crps",
    "log1p_precip",
]
