"""Universal document-agnostic analytics and reconciliation package."""

from src.analytics.engine import (
    CatalogApplicability,
    DocumentProfile,
    NumericColumnStat,
    RECONCILIATION_TOLERANCE,
    ReconciliationStatus,
    ReconciliationSummary,
    SpendRollupEntry,
    UniversalAnalytics,
    build_document_analytics,
    compute_decimal_stats,
)

__all__ = [
    "CatalogApplicability",
    "DocumentProfile",
    "NumericColumnStat",
    "RECONCILIATION_TOLERANCE",
    "ReconciliationStatus",
    "ReconciliationSummary",
    "SpendRollupEntry",
    "UniversalAnalytics",
    "build_document_analytics",
    "compute_decimal_stats",
]
