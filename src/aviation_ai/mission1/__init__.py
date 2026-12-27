"""Mission 1: Object Detection inference, anti-duplicate WBF, augmentations, and motion/landing attributes."""

from aviation_ai.mission1.attributes import (
    EgoCompensatedMotionEstimator,
    LandingSuitabilityJudge,
    compute_ego_pixel_shift_from_pose,
)
from aviation_ai.mission1.augmentations import (
    apply_spec_batch_augmentations,
    apply_spec_image_augmentation,
    build_spec_augmentations,
)
from aviation_ai.mission1.detector import Mission1Detector
from aviation_ai.mission1.pad_classifier import (
    PadObstacleClassifier,
    synthesize_cast_shadow_clean_pad,
    synthesize_obstructed_pad,
)
from aviation_ai.mission1.postprocess import (
    SINGLE_RECT_1920,
    SLICE_1080P_2X1088_PLUS_FULL,
    TILED_2X2_PLUS_FULL,
    TILED_4K_3X2_PLUS_FULL,
    CausalTrackletFilter,
    generate_slices_1080p,
    generate_tiles_2x2,
    generate_tiles_3x2,
    select_inference_mode,
    suppress_cross_class_riders,
    weighted_boxes_fusion_and_dedup,
)

__all__ = [
    "CausalTrackletFilter",
    "EgoCompensatedMotionEstimator",
    "LandingSuitabilityJudge",
    "Mission1Detector",
    "PadObstacleClassifier",
    "SINGLE_RECT_1920",
    "SLICE_1080P_2X1088_PLUS_FULL",
    "TILED_2X2_PLUS_FULL",
    "TILED_4K_3X2_PLUS_FULL",
    "apply_spec_batch_augmentations",
    "apply_spec_image_augmentation",
    "build_spec_augmentations",
    "compute_ego_pixel_shift_from_pose",
    "generate_slices_1080p",
    "generate_tiles_2x2",
    "generate_tiles_3x2",
    "select_inference_mode",
    "suppress_cross_class_riders",
    "synthesize_cast_shadow_clean_pad",
    "synthesize_obstructed_pad",
    "weighted_boxes_fusion_and_dedup",
]
