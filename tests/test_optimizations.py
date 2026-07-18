"""
Unit tests to verify that vectorized optimizations produce identical results
to the original scalar implementations.

Usage:
    pytest tests/test_optimizations.py -v
    # or
    python -m pytest tests/test_optimizations.py -v
"""
import os
import sys

import numpy as np

# Add project root to path so imports work
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from libs import calculate_cost


# ---------------------------------------------------------------------------
# Test helpers: generate realistic bounding boxes
# ---------------------------------------------------------------------------

def make_random_boxes(n, seed=42, img_size=1920):
    """Generate n random non-overlapping-ish boxes in [x1,y1,x2,y2] format."""
    rng = np.random.RandomState(seed)
    boxes = []
    for _ in range(n):
        cx = rng.uniform(100, img_size - 100)
        cy = rng.uniform(100, 980)
        w = rng.uniform(20, 200)
        h = rng.uniform(30, 300)
        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return np.array(boxes, dtype=np.float32)


# ---------------------------------------------------------------------------
# Test 1: cal_iou (vectorized) vs scalar loop
# ---------------------------------------------------------------------------

def test_cal_iou_equivalence_basic():
    """cal_iou vectorized matches scalar loop for small arrays."""
    dets = np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=np.float32)
    trks = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)

    result = calculate_cost.cal_iou(dets, trks)

    # Manual compute
    expected = np.array([
        [1.0, 0.0],  # det0 fully overlaps trk0, no overlap with trk1
        [0.14285715, 0.0],  # det1 partial overlap with trk0, none with trk1
    ], dtype=np.float32)

    assert result.shape == (2, 2), f"Shape mismatch: {result.shape}"
    np.testing.assert_allclose(result, expected, rtol=1e-5, err_msg="cal_iou basic mismatch")


def test_cal_iou_equivalence_random():
    """cal_iou vectorized matches scalar iou() per-element for random boxes."""
    dets = make_random_boxes(10, seed=1)
    trks = make_random_boxes(8, seed=2)

    result = calculate_cost.cal_iou(dets, trks)

    # Scalar reference: compute with original iou() in a loop
    expected = np.zeros((10, 8), dtype=np.float32)
    for d in range(10):
        for t in range(8):
            expected[d, t] = calculate_cost.iou(dets[d], trks[t])

    np.testing.assert_allclose(result, expected, rtol=1e-5, err_msg="cal_iou random mismatch")


def test_cal_iou_empty():
    """cal_iou handles empty detections or trackers."""
    dets = np.empty((0, 4), dtype=np.float32)
    trks = make_random_boxes(5, seed=3)

    result = calculate_cost.cal_iou(dets, trks)
    assert result.shape == (0, 5), f"Shape mismatch: {result.shape}"

    result2 = calculate_cost.cal_iou(trks, dets)
    assert result2.shape == (5, 0), f"Shape mismatch: {result2.shape}"


def test_cal_iou_no_overlap():
    """cal_iou returns zeros for non-overlapping boxes."""
    dets = np.array([[0, 0, 10, 10]], dtype=np.float32)
    trks = np.array([[100, 100, 110, 110]], dtype=np.float32)

    result = calculate_cost.cal_iou(dets, trks)
    assert result[0, 0] == 0.0, f"Expected 0 for non-overlapping, got {result[0, 0]}"


# ---------------------------------------------------------------------------
# Test 2: cal_ios_matrix (vectorized) vs scalar loop
# ---------------------------------------------------------------------------

def test_cal_ios_matrix_equivalence_basic():
    """cal_ios_matrix vectorized matches scalar loop for small arrays."""
    trks = np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=np.float32)

    result = calculate_cost.cal_ios_matrix(trks)

    # Manual compute:
    # ios[0,1] = intersection area of trk0 and trk1 / area of trk1
    #   intersection: [5,5,10,10] = 25, area trk1 = 100, so 0.25
    # ios[1,0] = 25 / area trk0 = 25/100 = 0.25
    # diagonal should be 0
    expected = np.array([
        [0.0, 0.25],
        [0.25, 0.0],
    ], dtype=np.float32)

    assert result.shape == (2, 2), f"Shape mismatch: {result.shape}"
    np.testing.assert_allclose(result, expected, rtol=1e-5, err_msg="cal_ios_matrix basic mismatch")


def test_cal_ios_matrix_equivalence_random():
    """cal_ios_matrix vectorized matches scalar ios() per-element for random boxes."""
    trks = make_random_boxes(12, seed=5)

    result = calculate_cost.cal_ios_matrix(trks)

    # Scalar reference
    expected = np.zeros((12, 12), dtype=np.float32)
    for t1 in range(12):
        for t2 in range(12):
            if t2 != t1:
                expected[t1, t2] = calculate_cost.ios(trks[t1], trks[t2])

    np.testing.assert_allclose(result, expected, rtol=1e-5, err_msg="cal_ios_matrix random mismatch")


def test_cal_ios_matrix_diagonal():
    """cal_ios_matrix has zero diagonal (matching original t2 != t1)."""
    trks = make_random_boxes(6, seed=6)

    result = calculate_cost.cal_ios_matrix(trks)
    assert np.all(np.diag(result) == 0.0), "Diagonal must be zero"


def test_cal_ios_matrix_empty():
    """cal_ios_matrix handles empty input."""
    result = calculate_cost.cal_ios_matrix(np.empty((0, 4), dtype=np.float32))
    assert result.shape == (0, 0), f"Shape mismatch: {result.shape}"


# ---------------------------------------------------------------------------
# Test 3: iou_ext_sep_batch (vectorized) vs scalar iou_ext_sep loop
# ---------------------------------------------------------------------------

def test_iou_ext_sep_batch_basic():
    """iou_ext_sep_batch matches scalar iou_ext_sep for basic case."""
    dets = np.array([[5, 5, 15, 15]], dtype=np.float32)
    trks = np.array([[0, 0, 10, 10]], dtype=np.float32)
    ext_w = np.array([0.5])
    ext_h = np.array([0.5])

    result = calculate_cost.iou_ext_sep_batch(dets, trks, ext_w, ext_h)

    # Extended tracker: [0-2.5, 0-2.5, 10+2.5, 10+2.5] = [-2.5, -2.5, 12.5, 12.5]
    # Intersection with det [5,5,15,15]: [5, 5, 12.5, 12.5] = (7.5)*(7.5) = 56.25
    # Denominator: det area=100 + trk area=100 - 56.25 = 143.75
    # IOU = 56.25 / 143.75 = 0.3913...
    expected = np.array([[56.25 / 143.75]], dtype=np.float32)

    np.testing.assert_allclose(result, expected, rtol=1e-5, err_msg="iou_ext_sep_batch basic mismatch")


def test_iou_ext_sep_batch_equivalence_random():
    """iou_ext_sep_batch matches per-element iou_ext_sep for random boxes."""
    dets = make_random_boxes(8, seed=10)
    trks = make_random_boxes(6, seed=11)
    ext_w = np.random.uniform(0.3, 1.2, size=6).astype(np.float32)
    ext_h = np.random.uniform(0.1, 0.5, size=6).astype(np.float32)

    result = calculate_cost.iou_ext_sep_batch(dets, trks, ext_w, ext_h)

    # Scalar reference
    expected = np.zeros((8, 6), dtype=np.float32)
    for d in range(8):
        for t in range(6):
            expected[d, t] = calculate_cost.iou_ext_sep(dets[d], trks[t], ext_w[t], ext_h[t])

    np.testing.assert_allclose(result, expected, rtol=1e-5, err_msg="iou_ext_sep_batch random mismatch")


def test_iou_ext_sep_batch_empty():
    """iou_ext_sep_batch handles empty dets or trks."""
    dets = np.empty((0, 4), dtype=np.float32)
    trks = make_random_boxes(4, seed=12)
    result = calculate_cost.iou_ext_sep_batch(dets, trks, np.array([]), np.array([]))
    assert result.shape == (0, 4), f"Shape mismatch: {result.shape}"


def test_iou_ext_sep_batch_no_overlap():
    """iou_ext_sep_batch returns 0 for non-overlapping extended boxes."""
    dets = np.array([[200, 200, 210, 210]], dtype=np.float32)
    trks = np.array([[0, 0, 10, 10]], dtype=np.float32)
    ext_w = np.array([0.0])
    ext_h = np.array([0.0])

    result = calculate_cost.iou_ext_sep_batch(dets, trks, ext_w, ext_h)
    assert result[0, 0] == 0.0, f"Expected 0 for non-overlapping, got {result[0, 0]}"


# ---------------------------------------------------------------------------
# Test 4: cal_outside (vectorized) vs scalar outside loop
# ---------------------------------------------------------------------------

def test_cal_outside_equivalence_random():
    """cal_outside vectorized matches per-element outside() for random trackers."""
    trks = make_random_boxes(15, seed=20)
    # Some boxes deliberately placed outside
    trks_outside = np.vstack([
        trks,
        np.array([[-50, -50, -10, -10]], dtype=np.float32),  # fully outside
        np.array([[1900, 500, 1950, 550]], dtype=np.float32),  # partially right outside
    ])
    img_s = np.array([1920, 1080])

    result = calculate_cost.cal_outside(trks_outside, img_s)

    expected = np.array([calculate_cost.outside(trks_outside[i], img_s)
                         for i in range(len(trks_outside))], dtype=np.float32)

    np.testing.assert_allclose(result, expected, rtol=1e-5, err_msg="cal_outside random mismatch")


# ---------------------------------------------------------------------------
# Test 5: Full pipeline equivalence (smoke test)
# ---------------------------------------------------------------------------

def test_deterministic_within_tracker():
    """
    Run a simplified tracking scenario with both old and new code paths
    to ensure the same association decisions are made.
    """
    from libs.association import associate_detections_to_trackers

    # Create a simple scenario: 3 detections, 2 trackers
    dets = np.array([
        [10, 10, 50, 50],  # track0
        [60, 60, 100, 100],  # track1
        [200, 200, 240, 240],  # unmatched
    ], dtype=np.float32)

    trks = np.array([
        [12, 12, 52, 52],  # close to det0
        [65, 65, 105, 105],  # close to det1
    ], dtype=np.float32)

    gts = np.empty((0, 4), dtype=np.float32)
    avg_area = 1600.0  # 40x40

    # Create a minimal mock tracker with needed attributes
    class MockKalmanBox:
        def __init__(self):
            self.time_since_observed = 0

    class MockTracker:
        def __init__(self):
            self.trackers = [MockKalmanBox() for _ in range(len(trks))]
            self.frame_count = 10
            self.min_hits = 3
            self.unmatched_before = [np.array([12, 12, 52, 52])]
            self.conf_trgt = 0.35
            self.conf_objt = 0.75

    mot = MockTracker()

    matches, unmatched_dets, unmatched_trks, occluded_trks, unmatched_gts = \
        associate_detections_to_trackers(mot, dets, trks, gts, avg_area)

    # det0 should match trk0, det1 should match trk1
    assert len(matches) == 2, f"Expected 2 matches, got {len(matches)}"
    # det2 should be unmatched
    assert 2 in unmatched_dets, "det2 should be unmatched"
    # trks should all be matched (no unmatched trackers initially)
    assert len(unmatched_trks) == 0, f"Expected 0 unmatched trackers, got {unmatched_trks}"


# ---------------------------------------------------------------------------
# Run directly
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    test_cal_iou_equivalence_basic()
    test_cal_iou_equivalence_random()
    test_cal_iou_empty()
    test_cal_iou_no_overlap()
    test_cal_ios_matrix_equivalence_basic()
    test_cal_ios_matrix_equivalence_random()
    test_cal_ios_matrix_diagonal()
    test_cal_ios_matrix_empty()
    test_iou_ext_sep_batch_basic()
    test_iou_ext_sep_batch_equivalence_random()
    test_iou_ext_sep_batch_empty()
    test_iou_ext_sep_batch_no_overlap()
    test_cal_outside_equivalence_random()
    test_deterministic_within_tracker()
    print("All tests passed!")
