"""Prediction and anti-collapse losses for OpenJEPA-WM."""

from jepa_wm.losses.anti_collapse import (
    compute_kdr_sge_loss,
    kernel_dispersion_loss,
)
from jepa_wm.losses.prediction import (
    compute_multiscale_ar_loss,
    compute_step_velocity_loss,
    get_horizon_schedule,
    log_cosh_loss,
)

__all__ = [
    "compute_kdr_sge_loss",
    "compute_multiscale_ar_loss",
    "compute_step_velocity_loss",
    "get_horizon_schedule",
    "kernel_dispersion_loss",
    "log_cosh_loss",
]
