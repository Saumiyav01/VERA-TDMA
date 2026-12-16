"""Compatibility re-exports; see ``verify.tdma_verifier``."""

from .verify.tdma_verifier import (
    ScheduleViolation,
    VerificationResult,
    verify_matrix_consistency,
    verify_schedule,
)

__all__ = [
    "ScheduleViolation",
    "VerificationResult",
    "verify_matrix_consistency",
    "verify_schedule",
]
