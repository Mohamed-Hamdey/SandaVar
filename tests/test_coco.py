from sandavar.pose.coco import LIMB_ENDPOINTS, N_KEYPOINTS, SKELETON_EDGES, Coco


def test_indices() -> None:
    assert Coco.NOSE == 0
    assert Coco.L_WRIST == 9
    assert Coco.R_ANKLE == 16
    assert len(Coco) == N_KEYPOINTS == 17


def test_edges_in_range() -> None:
    for a, b in SKELETON_EDGES:
        assert 0 <= int(a) < N_KEYPOINTS
        assert 0 <= int(b) < N_KEYPOINTS


def test_limb_endpoints() -> None:
    assert set(LIMB_ENDPOINTS) == {
        Coco.L_WRIST,
        Coco.R_WRIST,
        Coco.L_ANKLE,
        Coco.R_ANKLE,
    }
