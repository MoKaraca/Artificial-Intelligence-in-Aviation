"""Runtime detection, adaptive SAHI slicing, WBF, optical-flow tracking, and anomaly package."""

from .anomaly_classifier import (
    AnomalyCluster,
    CollisionChainAnomalyTracker,
    DetectionBox,
    annotate_frame,
    classify_clusters,
    encode_snapshot_b64,
)
from .detector import (
    AsyncDetectorWrapper,
    BaseDetector,
    NullDetector,
    SimDetector,
    YoloDetector,
    create_detector,
)
from .lk_propagator import SparseLKPropagator
from .slicing import (
    DEFAULT_CLASS_CONF_THRESHOLDS,
    SPEC_CLASS_NAMES,
    clamp_box,
    compute_adaptive_slices,
    compute_iou_one_to_many,
    draw_slice_seam_guides,
    generate_slices_1080p,
    generate_tiles_4k_3x2,
    parse_class_conf_thresholds,
    parse_target_classes,
    suppress_cross_class_riders,
    wbf_and_dedup,
)

__all__ = [
    "AnomalyCluster",
    "AsyncDetectorWrapper",
    "BaseDetector",
    "CollisionChainAnomalyTracker",
    "DEFAULT_CLASS_CONF_THRESHOLDS",
    "DetectionBox",
    "NullDetector",
    "SPEC_CLASS_NAMES",
    "SimDetector",
    "SparseLKPropagator",
    "YoloDetector",
    "annotate_frame",
    "clamp_box",
    "classify_clusters",
    "compute_adaptive_slices",
    "compute_iou_one_to_many",
    "create_detector",
    "draw_slice_seam_guides",
    "encode_snapshot_b64",
    "generate_slices_1080p",
    "generate_tiles_4k_3x2",
    "parse_class_conf_thresholds",
    "parse_target_classes",
    "suppress_cross_class_riders",
    "wbf_and_dedup",
]
