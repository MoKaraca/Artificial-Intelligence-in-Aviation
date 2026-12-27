"""Mission 3: Open-set multi-modal reference object matching (3 benchmarkable architectures)."""

from aviation_ai.mission3.matcher import (
    BaseMission3Matcher,
    DenseWarpRoMaMatcher,
    DualPathwayDINOv2MinimaMatcher,
    OpenWorldMetricAdapterMatcher,
    ReferenceObjectBank,
    TemporalMatchGate,
)

__all__ = [
    "BaseMission3Matcher",
    "DenseWarpRoMaMatcher",
    "DualPathwayDINOv2MinimaMatcher",
    "OpenWorldMetricAdapterMatcher",
    "ReferenceObjectBank",
    "TemporalMatchGate",
]
