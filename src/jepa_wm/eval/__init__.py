"""Evaluation subpackage."""

from jepa_wm.eval.geometry import (
    wrap_angle,
    compute_effective_ranks,
    compute_align_rho,
    compute_jaggedness,
    compute_geometry_metrics,
)
from jepa_wm.eval.probes import (
    fit_ridge_probe,
    evaluate_rollout_probes,
)
from jepa_wm.eval.cem import (
    plan_cem_flat_l2,
    check_pusht_success,
    evaluate_cem_pusht,
)

__all__ = [
    "wrap_angle",
    "compute_effective_ranks",
    "compute_align_rho",
    "compute_jaggedness",
    "compute_geometry_metrics",
    "fit_ridge_probe",
    "evaluate_rollout_probes",
    "plan_cem_flat_l2",
    "check_pusht_success",
    "evaluate_cem_pusht",
]
