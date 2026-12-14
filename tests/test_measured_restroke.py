import numpy as np

from src.runtime.closed_loop import synthesize_closed_loop_corrections


def test_measured_restroke_does_not_connect_separate_deficits():
    paper = np.full((100, 120, 3), 255, dtype=np.uint8)
    target = np.zeros((100, 120), dtype=np.float32)
    target[44, 10:101] = .55
    actual = paper.copy()
    actual[44, 10:101] = 115
    actual[44, 20:32] = 255
    actual[44, 70:81] = 255
    line = {"stroke_id": "contour", "object_id": "eye", "role": "primary_contour",
            "primitive_type": "VariableWidthStroke", "points_xy": [[x, 44] for x in range(10, 101)]}
    corrections, _, _, _ = synthesize_closed_loop_corrections(
        actual, target, None, [line], (255, 255, 255), 1, "", max_restroke_actions=2,
    )
    assert len(corrections) == 2
    for action, (left, right) in zip(corrections, [(20, 31), (70, 80)], strict=True):
        assert action["geometry_ref"] == "contour"
        assert all(left <= p["x"] <= right for p in action["points"])


def test_closed_loop_reserves_budget_for_missed_ridge_touchups() -> None:
    import numpy as np
    from src.runtime.closed_loop import synthesize_closed_loop_corrections

    h, w = 64, 64
    paper = [248, 245, 238]
    # Canvas is blank paper
    canvas = np.broadcast_to(np.array(paper, dtype=np.uint8)[None, None, :], (h, w, 3)).copy()
    target = np.zeros((h, w), dtype=np.float32)
    # 6 existing under-inked primitives along y=10..35
    prims = []
    for k in range(6):
        y = 10 + k * 5
        target[y - 1 : y + 2, 8:50] = 0.55
        prims.append({
            "stroke_id": f"STK_{k}",
            "primitive_type": "VariableWidthStroke",
            "object_id": "eye_left",
            "role": "primary_contour",
            "points_xy": [[float(x), float(y)] for x in range(8, 50, 2)],
            "widths_px": [2.2] * 21,
            "darkness": [0.55] * 21,
            "color_srgb_u8": [35, 35, 35],
        })
    # Plus an unrepresented missed ridge at y=54
    target[53:56, 12:48] = 0.65

    acts, _, _, diag = synthesize_closed_loop_corrections(
        current_canvas_rgb_u8=canvas,
        target_darkness=target,
        highlight_guard_mask=None,
        primitives=prims,
        paper_rgb_u8=paper,
        base_action_idx=100,
        prev_action_id="S000099",
        max_erase_strokes=0,
        max_restroke_actions=5,
    )
    assert diag["residual_restroke_actions"] <= 4
    assert diag["missed_ridge_touchup_actions"] >= 1
    assert any(a.get("skill_ref") == "closed_loop_missed_ridge_touchup_v1" for a in acts)
