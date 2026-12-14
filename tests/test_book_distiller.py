"""Unit tests for Step 2 One-Click Book & Tutorial Distiller."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.distillation.book_distiller import distill_book_to_dkh
from src.v2.dkh import DrawingKnowledgeHub


def test_book_distiller_markdown_offline_dedup_and_search(tmp_path: Path) -> None:
    book = tmp_path / "loomis_notes.md"
    book.write_text(
        "# Head Construction Proportions\n"
        "Always establish the cranial sphere and center axis before drawing eyes.\n"
        "Never darken eye contours before head proportions are verified.\n\n"
        "# Hair Clump Flow\n"
        "Group hair into major sweeping clumps following gravity.\n"
        "Avoid drawing isolated noodle strands without a flow guide.\n\n"
        "# Head Construction Proportions\n"
        "Duplicate heading should be deduplicated cleanly.\n",
        encoding="utf-8",
    )
    khub = tmp_path / "khub"
    res = distill_book_to_dkh(
        book,
        knowledge_root=khub,
        release_id="rel_v3_book_test",
        skill_version="3.0.0",
        use_llm=False,
    )
    assert res["kc_cards_created"] == 2
    assert res["duplicates_skipped"] == 1

    hub = DrawingKnowledgeHub(khub)
    hits = hub.search("cranial sphere", release_id="rel_v3_book_test")
    assert len(hits) == 1
    assert "head" in hits[0]["card"]["applicable_objects"]
    assert len(hits[0]["card"]["counter_examples"]) >= 1


def test_book_distiller_llm_mode_extracts_kc_and_ke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.v2.llm_planner as lp

    book = tmp_path / "eye_shading.txt"
    book.write_text("Preserve the specular highlight on the upper iris and taper exit strokes cleanly.", encoding="utf-8")
    monkeypatch.setattr(
        lp,
        "call_multimodal_relay_planner",
        lambda *a, **k: (
            {
                "concept": "Eye Highlight Preservation & Taper",
                "theory_explanation": "Leaving specular highlights untouched keeps gaze luminous.",
                "applicable_objects": ["eye"],
                "applicable_stages": ["lineart", "shading_wash"],
                "strategy": "Protect specular highlight mask and apply tapered exit strokes.",
                "counter_examples": ["Never hatch over eye specular highlights"],
                "optional_operator": "EXPRESSIVE_STROKE",
                "optional_params": {"entry_taper": 0.12, "exit_taper": 0.28},
                "confidence": 0.90,
            },
            {"model": "mock-llm"},
        ),
    )
    res = distill_book_to_dkh(
        book,
        knowledge_root=tmp_path / "khub_llm",
        release_id="rel_v3_book_llm",
        skill_version="3.0.0",
        use_llm=True,
    )
    assert res["kc_cards_created"] == 1
    assert res["ke_rules_created"] == 1
