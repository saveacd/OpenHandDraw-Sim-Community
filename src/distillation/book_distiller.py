"""Step 2: One-Click Drawing Book & Tutorial Distiller (`src/distillation/book_distiller.py`).

Ingests authorized drawing textbooks/tutorials (`.md`, `.txt`, `.json`, or `.pdf`),
chunks them with exact source locators, extracts structured K-C cognitive theory cards
(and optional executable K-E parameter rules) via either:
  - Live LLM relay extraction (`use_llm=True`), or
  - Deterministic structured Markdown/JSON parser (`use_llm=False`),
deduplicates by normalized concept, validates against DKH + Artist Skill IR, and publishes
an immutable DKH release.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.distillation.knowledge_compiler import IMPLEMENTED_R2_OPERATORS, compile_artist_skill_ir
from src.v2.dkh import DrawingKnowledgeHub, sha256_file

BOOK_DISTILLER_VERSION = "v3.0-book-distiller"


@dataclass
class TextChunk:
    chunk_index: int
    locator: str
    heading: str
    text: str


def load_book_chunks(book_path: Path, *, max_chars: int = 2400) -> list[TextChunk]:
    """Read `.md`, `.txt`, `.json`, or `.pdf` into locator-tagged sections."""
    ext = book_path.suffix.lower()
    if ext == ".json":
        doc = json.loads(book_path.read_text(encoding="utf-8"))
        axioms = doc.get("axioms") if isinstance(doc, dict) else None
        if isinstance(axioms, list) and axioms:
            chunks: list[TextChunk] = []
            for idx, ax in enumerate(axioms, 1):
                heading = str(ax.get("axiom_id") or f"axiom_{idx}")
                loc = str((ax.get("evidence") or {}).get("locator") or f"{book_path.name}#axiom_{idx}")
                chunks.append(TextChunk(idx, loc, heading, json.dumps(ax, ensure_ascii=False)))
            return chunks
        raw = json.dumps(doc, ensure_ascii=False, indent=2)
    elif ext == ".pdf":
        raw_pages: list[tuple[int, str]] = []
        try:
            import pypdf  # type: ignore

            reader = pypdf.PdfReader(str(book_path))
            for pno, page in enumerate(reader.pages, 1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    raw_pages.append((pno, txt))
        except ImportError:
            try:
                import fitz  # type: ignore

                with fitz.open(str(book_path)) as doc_pdf:
                    for pno, page in enumerate(doc_pdf, 1):
                        txt = page.get_text("text").strip()
                        if txt:
                            raw_pages.append((pno, txt))
            except ImportError as exc:
                raise RuntimeError(
                    "PDF distillation requires `pypdf` or `pymupdf` (fitz); "
                    "install one or convert the book to .md/.txt first."
                ) from exc
        chunks = []
        idx = 0
        for pno, txt in raw_pages:
            for off in range(0, len(txt), max_chars):
                idx += 1
                sub = txt[off : off + max_chars].strip()
                if sub:
                    chunks.append(TextChunk(idx, f"{book_path.name}:page_{pno}", f"Page {pno}", sub))
        return chunks
    else:
        raw = book_path.read_text(encoding="utf-8")

    # Markdown / plain-text heading-aware chunking
    lines = raw.splitlines()
    sections: list[tuple[str, int, int, list[str]]] = []
    cur_heading = book_path.stem
    cur_start = 1
    cur_buf: list[str] = []
    for lno, line in enumerate(lines, 1):
        m = re.match(r"^\s{0,3}#{1,4}\s+(.+?)\s*$", line)
        if m:
            if cur_buf and "\n".join(cur_buf).strip():
                sections.append((cur_heading, cur_start, lno - 1, cur_buf))
            cur_heading = m.group(1).strip()
            cur_start = lno
            cur_buf = []
        else:
            cur_buf.append(line)
    if cur_buf and "\n".join(cur_buf).strip():
        sections.append((cur_heading, cur_start, len(lines), cur_buf))

    chunks = []
    idx = 0
    for heading, s_line, e_line, buf in sections:
        body = "\n".join(buf).strip()
        if len(body) < 12:
            continue
        for off in range(0, len(body), max_chars):
            idx += 1
            sub = body[off : off + max_chars].strip()
            if sub:
                chunks.append(TextChunk(idx, f"{book_path.name}:L{s_line}-L{e_line}", heading, sub))
    return chunks


def _infer_objects_and_stages(text: str) -> tuple[list[str], list[str]]:
    low = text.lower()
    objs: list[str] = []
    if any(k in low for k in ("eye", "iris", "lash", "眼", "瞳", "睫")):
        objs.append("eye")
    if any(k in low for k in ("glass", "eyewear", "spectacle", "眼镜", "镜框")):
        objs.append("eyewear_glasses")
    if any(k in low for k in ("hair", "bang", "发", "刘海", "发束")):
        objs.append("hair_clump")
    if any(k in low for k in ("head", "face", "jaw", "skull", "loomis", "头", "脸", "颅", "五官")):
        objs.append("head")
    if any(k in low for k in ("hand", "finger", "手", "指")):
        objs.append("hand")
    if any(k in low for k in ("cloth", "garment", "fold", "drape", "衣", "褶")):
        objs.append("garment")
    if not objs:
        objs = ["any"]

    stages: list[str] = []
    if any(k in low for k in ("draft", "construction", "proportion", "loomis", "起稿", "大形", "比例", "结构", "草稿")):
        stages.append("structure_draft")
    if any(k in low for k in ("contour", "lineart", "line weight", "taper", "勾线", "轮廓", "线稿", "笔锋")):
        stages.append("lineart")
    if any(k in low for k in ("shad", "hatch", "tone", "shadow", "highlight", "排线", "铺调", "明暗", "阴影", "高光")):
        stages.append("shading_wash")
    if not stages:
        stages = ["structure_draft", "lineart", "shading_wash"]
    return objs, stages


def _extract_card_deterministic(chunk: TextChunk) -> dict[str, Any]:
    """Deterministic parser for structured Markdown/JSON theory chunks (no LLM required)."""
    try:
        parsed = json.loads(chunk.text)
        if isinstance(parsed, dict) and parsed.get("rationale"):
            frule = parsed.get("formal_rule") or {}
            op = str(frule.get("op") or "")
            return {
                "concept": str(parsed.get("axiom_id") or chunk.heading),
                "theory_explanation": str(parsed["rationale"]),
                "applicable_objects": list(parsed.get("applies_to") or ["any"]),
                "applicable_stages": list(parsed.get("applicable_stages") or ["structure_draft", "lineart", "shading_wash"]),
                "strategy": f"Apply {op or 'theory_prior'}: {parsed['rationale'][:140]}",
                "counter_examples": list(parsed.get("counter_examples") or []),
                "formal_rule": frule if isinstance(frule, dict) else {},
                "confidence": 0.88,
            }
    except (json.JSONDecodeError, TypeError):
        pass

    lines = [ln.strip("-*• \t") for ln in chunk.text.splitlines() if ln.strip()]
    counter_examples = [
        ln for ln in lines if any(k in ln.lower() for k in ("avoid", "never", "don't", "do not", "禁忌", "不要", "禁止", "切忌"))
    ]
    strategy_lines = [
        ln for ln in lines if ln not in counter_examples and len(ln) >= 8
    ]
    objs, stages = _infer_objects_and_stages(chunk.heading + " " + chunk.text)
    return {
        "concept": chunk.heading[:100],
        "theory_explanation": " ".join(strategy_lines[:3])[:420] or chunk.text[:300],
        "applicable_objects": objs,
        "applicable_stages": stages,
        "strategy": (strategy_lines[0] if strategy_lines else chunk.heading)[:220],
        "counter_examples": counter_examples[:4],
        "formal_rule": {},
        "confidence": 0.80,
    }


def _extract_card_via_llm(chunk: TextChunk) -> dict[str, Any] | None:
    from src.v2.llm_planner import call_multimodal_relay_planner, load_local_env

    load_local_env()
    prompt = (
        "Distill the following drawing textbook/tutorial excerpt into ONE structured JSON cognitive card.\n"
        f"Source locator: {chunk.locator}\nHeading: {chunk.heading}\nExcerpt:\n{chunk.text}\n\n"
        "Return JSON ONLY with keys:\n"
        "- concept (short title)\n"
        "- theory_explanation (concise principle)\n"
        "- applicable_objects (subset of ['head','eye','eyewear_glasses','hair_clump','hand','garment','any'])\n"
        "- applicable_stages (subset of ['structure_draft','lineart','shading_wash'])\n"
        "- strategy (actionable drawing decision rule)\n"
        "- counter_examples (list of mistakes/taboos to avoid)\n"
        "- optional_operator (one of MOTOR_BIOMECHANICS, EXPRESSIVE_STROKE, CONTOUR_REFINEMENT, VOLUMETRIC_HATCHING, or null)\n"
        "- optional_params (dict of safe numeric params if explicitly supported, else {})\n"
        "- confidence (float 0.1..0.95)"
    )
    parsed, _ = call_multimodal_relay_planner(prompt, image_paths=None, mode="economy")
    if not isinstance(parsed, dict) or not parsed.get("concept") or not parsed.get("strategy"):
        return None
    frule: dict[str, Any] = {}
    op = parsed.get("optional_operator")
    if isinstance(op, str) and op in IMPLEMENTED_R2_OPERATORS and isinstance(parsed.get("optional_params"), dict):
        frule = {"op": op, **parsed["optional_params"]}
    return {
        "concept": str(parsed["concept"])[:120],
        "theory_explanation": str(parsed.get("theory_explanation") or ""),
        "applicable_objects": [str(x) for x in (parsed.get("applicable_objects") or ["any"])],
        "applicable_stages": [str(x) for x in (parsed.get("applicable_stages") or ["structure_draft", "lineart"])],
        "strategy": str(parsed["strategy"]),
        "counter_examples": [str(x) for x in (parsed.get("counter_examples") or [])],
        "formal_rule": frule,
        "confidence": float(max(0.1, min(0.95, float(parsed.get("confidence", 0.82))))),
    }


def distill_book_to_dkh(
    book_path: Path,
    *,
    knowledge_root: Path = Path("knowledge"),
    release_id: str = "rel_v3_0_book_distilled",
    skill_version: str = "3.0.0",
    use_llm: bool = False,
    max_chunks: int = 40,
    rights: str = "user_supplied_authorized_drawing_book_derived_non_verbatim",
    report_out: Path | None = None,
) -> dict[str, Any]:
    """Distill a drawing book/tutorial into verified K-C cards (and optional K-E skills) in DKH."""
    book_p = Path(book_path)
    if not book_p.is_file():
        raise FileNotFoundError(f"Book file not found: {book_p}")

    chunks = load_book_chunks(book_p)[: max(1, max_chunks)]
    src_sha = sha256_file(book_p)
    hub = DrawingKnowledgeHub(root=knowledge_root)
    src_id = f"SRC_BOOK_{src_sha[:12]}"
    hub.register_source(
        source_id=src_id,
        source_hash=src_sha,
        rights=rights,
        locator=book_p.name,
        kind="book_corpus",
        title=f"Distilled Drawing Book ({book_p.name})",
    )

    seen_concepts: set[str] = set()
    kc_items: list[dict[str, Any]] = []
    ke_items: list[dict[str, Any]] = []
    skipped_dups = 0

    for ch in chunks:
        extracted = _extract_card_via_llm(ch) if use_llm else _extract_card_deterministic(ch)
        if not extracted:
            continue
        norm_key = re.sub(r"\s+", " ", extracted["concept"].strip().lower())
        if norm_key in seen_concepts:
            skipped_dups += 1
            continue
        seen_concepts.add(norm_key)

        idx = len(kc_items) + 1
        ev_id = f"EV_BOOK_{src_sha[:8].upper()}_{idx:03d}"
        hub.register_evidence(
            evidence_id=ev_id,
            source_id=src_id,
            span=ch.locator,
            observation=extracted["theory_explanation"][:280] or extracted["concept"],
            intent_status="EXPLICIT_ARTIST",
            quality=extracted["confidence"],
            extra={"algo_version": BOOK_DISTILLER_VERSION, "book_sha256": src_sha},
        )

        kc_id = f"KC_BOOK_{src_sha[:8].upper()}_{idx:03d}"
        exec_refs: list[str] = []
        frule = extracted.get("formal_rule") or {}
        op_name = str(frule.get("op") or "")
        if op_name in IMPLEMENTED_R2_OPERATORS:
            params = {k: v for k, v in frule.items() if k != "op" and isinstance(v, (int, float))}
            ke_id = f"KE_BOOK_{src_sha[:8].upper()}_{idx:03d}"
            ir_check = compile_artist_skill_ir({
                "skill_id": f"{ke_id}__{skill_version}",
                "status": "promoted",
                "scope": {"region": extracted["applicable_objects"][0], "medium": "pencil"},
                "trigger": {"phase": extracted["applicable_stages"][0]},
                "operator": op_name,
                "parameters": params,
                "evidence": [ev_id],
            })
            if ir_check.get("ok"):
                ke_doc = {
                    "id": ke_id,
                    "version": skill_version,
                    "status": "PROMOTED",
                    "evidence_ids": [ev_id],
                    "operator": op_name,
                    "applicable_objects": extracted["applicable_objects"],
                    "applicable_stages": extracted["applicable_stages"],
                    "medium": "pencil",
                    "params": ir_check["compiled"]["parameters"],
                    "observability": {"source": "book_distiller", "pressure_observed": None, "velocity_observed": None},
                }
                ke_reg = hub.add_execution_skill(ke_doc)
                exec_refs.append(ke_id)
                ke_items.append({"id": ke_id, "version": skill_version, "operator": op_name, "rel_path": ke_reg["rel_path"]})

        card_doc = {
            "id": kc_id,
            "version": skill_version,
            "status": "PROMOTED",
            "evidence_ids": [ev_id],
            "concept": extracted["concept"],
            "theory_explanation": extracted["theory_explanation"],
            "intent_status": "EXPLICIT_ARTIST",
            "applicable_objects": extracted["applicable_objects"],
            "applicable_stages": extracted["applicable_stages"],
            "medium": "pencil",
            "strategy": extracted["strategy"],
            "counter_examples": extracted["counter_examples"],
            "execution_refs": exec_refs,
            "confidence": extracted["confidence"],
        }
        md_body = (
            f"# {extracted['concept']}\n\n"
            f"- **Source Locator**: `{ch.locator}`\n"
            f"- **Theory**: {extracted['theory_explanation']}\n"
            f"- **Strategy**: {extracted['strategy']}\n"
            f"- **Counter-Examples**: {'; '.join(extracted['counter_examples'])}\n"
        )
        kc_reg = hub.add_cognitive_card(card_doc, md_body, subdir="cognitive/theory")
        kc_items.append({"id": kc_id, "version": skill_version, "concept": extracted["concept"], "rel_path": kc_reg["rel_path"]})

    rel_manifest = hub.publish_release(release_id, include_only_promoted=True, latest_version_per_id=True)
    summary = {
        "algo_version": BOOK_DISTILLER_VERSION,
        "book_file": book_p.name,
        "book_sha256": src_sha,
        "release_id": release_id,
        "release_manifest_sha256": rel_manifest.get("manifest_sha256"),
        "chunks_processed": len(chunks),
        "kc_cards_created": len(kc_items),
        "ke_rules_created": len(ke_items),
        "duplicates_skipped": skipped_dups,
        "kc_items": kc_items,
        "ke_items": ke_items,
    }
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
