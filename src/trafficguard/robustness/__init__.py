"""TrafficGuard robustness package: outage simulation, causal imputation, and V1-V4 datasets."""

from trafficguard.robustness.imputation import (
    HistoricalFallbackLookup,
    causal_impute,
    corrupt_traffic_sequence,
)
from trafficguard.robustness.patterns import (
    ALL_OUTAGE_PATTERNS,
    PRINCIPAL_OUTAGE_PATTERNS,
    SUPPORTED_MISSING_COUNTS,
    derive_rng,
    generate_outage_mask,
    validate_outage_request,
)
from trafficguard.robustness.reliability_features import (
    EXPERIMENTAL_VERSIONS,
    assemble_version_features,
    compute_staleness,
    get_version_spec,
)
from trafficguard.robustness.robust_dataset import (
    TrafficGuardRobustDataset,
    create_robust_dataloader,
)
from trafficguard.robustness.scenarios import (
    SCENARIO_REGISTRY,
    OutageScenario,
    build_evaluation_scenario_manifest,
    generate_evaluation_masks,
    get_scenario,
    sample_training_scenario,
)

__all__ = [
    "ALL_OUTAGE_PATTERNS",
    "EXPERIMENTAL_VERSIONS",
    "HistoricalFallbackLookup",
    "OutageScenario",
    "PRINCIPAL_OUTAGE_PATTERNS",
    "SCENARIO_REGISTRY",
    "SUPPORTED_MISSING_COUNTS",
    "TrafficGuardRobustDataset",
    "assemble_version_features",
    "build_evaluation_scenario_manifest",
    "causal_impute",
    "compute_staleness",
    "corrupt_traffic_sequence",
    "create_robust_dataloader",
    "derive_rng",
    "generate_evaluation_masks",
    "generate_outage_mask",
    "get_scenario",
    "get_version_spec",
    "sample_training_scenario",
    "validate_outage_request",
]
