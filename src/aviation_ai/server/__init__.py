"""Fault-tolerant competition server client, schema layer, resilience guards, and local mock server."""

from aviation_ai.server.client import CompetitionServerClient
from aviation_ai.server.mock_server import MockCompetitionSession
from aviation_ai.server.resilience import (
    CorruptFrameDetector,
    FrameHealthReport,
    IdempotentFrameLedger,
    LatencyGovernor,
)
from aviation_ai.server.schemas import (
    LEGACY_TO_SPEC_CLS,
    SPEC_CLASS_NAMES,
    format_frame_prediction,
    parse_server_frame_entry,
)

__all__ = [
    "CompetitionServerClient",
    "CorruptFrameDetector",
    "FrameHealthReport",
    "IdempotentFrameLedger",
    "LEGACY_TO_SPEC_CLS",
    "LatencyGovernor",
    "MockCompetitionSession",
    "SPEC_CLASS_NAMES",
    "format_frame_prediction",
    "parse_server_frame_entry",
]
