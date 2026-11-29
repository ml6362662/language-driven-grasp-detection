import numpy as np
import pytest

from sgf_grasp.geometry.grasp import (
    GraspRectangle,
    angle_distance_deg,
    decode_dense_prediction,
    draw_dense_targets,
    is_successful_grasp,
    normalize_angle_deg,
    rotated_iou,
)


def test_parallel_jaw_angle_periodicity() -> None:
    assert normalize_angle_deg(100.0) == pytest.approx(-80.0)
    assert angle_distance_deg(89.0, -89.0) == pytest.approx(2.0)
    assert angle_distance_deg(10.0, 190.0) == pytest.approx(0.0)


def test_rotated_iou_identity_and_disjoint() -> None:
    grasp = GraspRectangle(50.0, 60.0, 40.0, 20.0, 25.0)
    assert rotated_iou(grasp, grasp) == pytest.approx(1.0, abs=1e-6)
    far = GraspRectangle(180.0, 180.0, 40.0, 20.0, 25.0)
    assert rotated_iou(grasp, far) == pytest.approx(0.0)


def test_official_success_criterion_checks_angle_and_iou() -> None:
    target = GraspRectangle(50.0, 50.0, 40.0, 20.0, 0.0)
    assert is_successful_grasp(target, [target])
    wrong_angle = GraspRectangle(50.0, 50.0, 40.0, 20.0, 45.0)
    assert not is_successful_grasp(wrong_angle, [target])
    wrong_location = GraspRectangle(150.0, 150.0, 40.0, 20.0, 0.0)
    assert not is_successful_grasp(wrong_location, [target])


def test_grasp_anything_conversion_flips_angle() -> None:
    grasp = GraspRectangle.from_grasp_anything([0.9, 10, 20, 30, 12, 25])
    assert grasp == GraspRectangle(10.0, 20.0, 30.0, 12.0, -25.0, 0.9)


def test_dense_target_decode_round_trip_at_center() -> None:
    target = GraspRectangle(80.0, 90.0, 48.0, 18.0, -30.0)
    maps = draw_dense_targets([target], (224, 224))
    # Force a unique quality maximum at the annotated center for deterministic
    # top-1 decoding while preserving all generated regression targets.
    maps["quality"][90, 80] = 2.0
    decoded = decode_dense_prediction(**maps)
    assert decoded.x == pytest.approx(80.0)
    assert decoded.y == pytest.approx(90.0)
    assert decoded.w == pytest.approx(48.0)
    assert decoded.h == pytest.approx(18.0)
    assert angle_distance_deg(decoded.theta_deg, target.theta_deg) < 1e-4
    assert np.count_nonzero(maps["quality"]) > 0
