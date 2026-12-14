"""One-Click Drawing Book & Tutorial Distiller CLI (`tools/v2_book_distiller.py`).

Usage:
  PYTHONPATH=. .venv/bin/python tools/v2_book_distiller.py \
      --book /path/to/drawing_book.md \
      --version 3.0.0 \
      --release-id rel_v3_0_book \
      [--use-llm]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.distillation.book_distiller import distill_book_to_dkh


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenHandDraw-Sim V3 Drawing Book & Tutorial Distiller")
    ap.add_argument("--book", type=Path, required=True, help="Path to .md, .txt, .json, or .pdf drawing book")
    ap.add_argument("--release-id", default="rel_v3_0_book_distilled")
    ap.add_argument("--version", default="3.0.0")
    ap.add_argument("--use-llm", action="store_true", help="Use configured multimodal/text LLM relay to extract cards")
    ap.add_argument("--max-chunks", type=int, default=40)
    ap.add_argument("--knowledge-root", type=Path, default=Path("knowledge"))
    ap.add_argument("--report-out", type=Path, default=None)
    args = ap.parse_args()

    res = distill_book_to_dkh(
        args.book,
        knowledge_root=args.knowledge_root,
        release_id=args.release_id,
        skill_version=args.version,
        use_llm=args.use_llm,
        max_chunks=args.max_chunks,
        report_out=args.report_out,
    )
    print(
        f"[OK] Book distilled: file={res['book_file']} chunks={res['chunks_processed']} "
        f"kc_cards={res['kc_cards_created']} ke_rules={res['ke_rules_created']} "
        f"release={res['release_id']}"
    )


if __name__ == "__main__":
    main()
