"""CLI entrypoint and verification tool for TonerHound."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tonerhound import __version__, resolve
from tonerhound.document.index import DocumentIndex
from tonerhound.models.types import ExtractionInput, ProvenanceStatus, ResolutionResult


def _flatten_json_to_extraction_inputs(data: Any) -> list[ExtractionInput]:
    """Convert various JSON shapes (dict, list of fields, question paper schema) into ExtractionInputs."""
    inputs: list[ExtractionInput] = []

    # Case 1: DocuMorph envelope {"total_questions": N, "questions": [...]}
    if isinstance(data, dict) and "questions" in data and isinstance(data["questions"], list):
        data = data["questions"]

    # Case 2: List of questions or list of extraction objects
    if isinstance(data, list):
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                inputs.append(ExtractionInput(field=f"item_{idx+1}", value=str(item)))
                continue

            # Check if this is already an ExtractionInput-like dict
            if "field" in item and ("value" in item or "evidence_text" in item):
                inputs.append(
                    ExtractionInput(
                        field=str(item.get("field", f"field_{idx+1}")),
                        value=item.get("value"),
                        evidence_text=item.get("evidence_text"),
                        field_context=item.get("field_context"),
                        page_hint=item.get("page_hint") or item.get("page") or item.get("page_number"),
                    )
                )
                continue

            # Question Paper / MCQ schema (e.g. DocuMorph / pdf-to-json)
            q_num = item.get("question_no") or item.get("question_number") or item.get("id") or (idx + 1)
            page_hint = item.get("page_number") or item.get("page") or item.get("page_hint")

            # Question text
            q_text = item.get("question") or item.get("question_text") or item.get("stem")
            if q_text:
                inputs.append(
                    ExtractionInput(
                        field=f"Q{q_num}.question",
                        value=str(q_text).strip(),
                        page_hint=int(page_hint) if page_hint is not None else None,
                    )
                )

            # Statements if present
            stmts = item.get("statements")
            if isinstance(stmts, list):
                for s_idx, stmt in enumerate(stmts):
                    inputs.append(
                        ExtractionInput(
                            field=f"Q{q_num}.statement_{s_idx+1}",
                            value=str(stmt).strip(),
                            page_hint=int(page_hint) if page_hint is not None else None,
                        )
                    )

            # Options
            options = item.get("options")
            if isinstance(options, dict):
                for opt_k, opt_v in sorted(options.items()):
                    inputs.append(
                        ExtractionInput(
                            field=f"Q{q_num}.option_{opt_k}",
                            value=str(opt_v).strip(),
                            page_hint=int(page_hint) if page_hint is not None else None,
                        )
                    )
            elif isinstance(options, list):
                opt_labels = ["A", "B", "C", "D", "E", "F"]
                for opt_idx, opt_v in enumerate(options):
                    label = opt_labels[opt_idx] if opt_idx < len(opt_labels) else str(opt_idx + 1)
                    inputs.append(
                        ExtractionInput(
                            field=f"Q{q_num}.option_{label}",
                            value=str(opt_v).strip(),
                            page_hint=int(page_hint) if page_hint is not None else None,
                        )
                    )

            # Exam reference
            exam_ref = item.get("exam_reference")
            if exam_ref:
                inputs.append(
                    ExtractionInput(
                        field=f"Q{q_num}.exam_reference",
                        value=str(exam_ref).strip(),
                        page_hint=int(page_hint) if page_hint is not None else None,
                    )
                )

            # Other custom fields if none of the above matched
            if not q_text and not options:
                for k, v in item.items():
                    if isinstance(v, (str, int, float, bool)):
                        inputs.append(
                            ExtractionInput(
                                field=f"item_{idx+1}.{k}",
                                value=v,
                                page_hint=int(page_hint) if page_hint is not None else None,
                            )
                        )

    # Case 3: Flat key-value dict {"total": "100", "invoice_no": "INV-1"}
    elif isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, dict):
                page_hint = v.get("page") or v.get("page_number") or v.get("page_hint")
                val = v.get("value", v)
                inputs.append(
                    ExtractionInput(
                        field=str(k),
                        value=val,
                        page_hint=int(page_hint) if page_hint is not None else None,
                    )
                )
            else:
                inputs.append(ExtractionInput(field=str(k), value=v))

    return inputs


def format_status(status: ProvenanceStatus) -> str:
    """Format provenance status for terminal display."""
    if status in {
        ProvenanceStatus.EXACT,
        ProvenanceStatus.NORMALIZED,
        ProvenanceStatus.FUZZY,
        ProvenanceStatus.MULTI_REGION,
    }:
        return "VERIFIED"
    if status in {ProvenanceStatus.AMBIGUOUS, ProvenanceStatus.DERIVED}:
        return "MISMATCH"
    return "HALLUCINATION"


def run_verification(
    pdf_path: Path,
    json_path: Path,
    backend: str = "pdfium",
    output_path: Path | None = None,
    strict: bool = False,
    verbose: bool = False,
) -> int:
    """Run verification between PDF and extraction JSON."""
    if not pdf_path.exists():
        print(f"Error: Source PDF not found: {pdf_path}", file=sys.stderr)
        return 1

    if not json_path.exists():
        print(f"Error: Extraction JSON not found: {json_path}", file=sys.stderr)
        return 1

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            raw_json = json.load(f)
    except Exception as e:
        print(f"Error reading JSON {json_path}: {e}", file=sys.stderr)
        return 1

    extraction_inputs = _flatten_json_to_extraction_inputs(raw_json)
    if not extraction_inputs:
        print("Warning: No extractable fields found in JSON file.", file=sys.stderr)
        return 0

    print("=" * 72)
    print(f"  TonerHound Evidence Verification Layer v{__version__}")
    print("=" * 72)
    print(f"Document   : {pdf_path.name}")
    print(f"Extraction : {json_path.name} ({len(extraction_inputs)} fields)")
    print(f"Backend    : {backend}")
    print("-" * 72)

    try:
        doc_index = DocumentIndex.from_pdf(pdf_path, backend=backend)
        results = resolve(document=doc_index, extraction=extraction_inputs, backend=backend)
        if not isinstance(results, list):
            results = [results]
    except Exception as e:
        print(f"Verification engine failure: {e}", file=sys.stderr)
        return 1

    verified_count = 0
    mismatch_count = 0
    hallucination_count = 0

    serialized_results: list[dict[str, Any]] = []

    print(f"{'STATUS':<15} {'PAGE':<6} {'CONF':<8} {'FIELD':<30}")
    print("-" * 72)

    for res in results:
        v_status = format_status(res.status)
        bbox_str = f"[{res.bbox.x:.2f}, {res.bbox.y:.2f}, {res.bbox.width:.2f}, {res.bbox.height:.2f}]" if res.bbox else "None"

        if v_status == "VERIFIED":
            verified_count += 1
            status_display = f"\033[32m✔ {res.status.value}\033[0m"
        elif v_status == "MISMATCH":
            mismatch_count += 1
            status_display = f"\033[33m? {res.status.value}\033[0m"
        else:
            hallucination_count += 1
            status_display = f"\033[31m✘ {res.status.value}\033[0m"

        page_str = str(res.page) if res.page is not None else "-"
        conf_str = f"{res.confidence:.2f}"

        field_name = res.field if len(res.field) <= 28 else res.field[:25] + "..."
        print(f"{status_display:<24} {page_str:<6} {conf_str:<8} {field_name:<30}")

        if verbose and res.matched_text:
            print(f"   Matched: {res.matched_text[:70]!r}")
            if res.bbox:
                print(f"   BBox: {bbox_str}")

        serialized_results.append({
            "field": res.field,
            "value": res.value,
            "status": v_status,
            "provenance_status": res.status.value,
            "is_grounded": res.is_grounded,
            "page": res.page,
            "bbox": res.bbox.to_coco() if res.bbox else None,
            "confidence": round(res.confidence, 4),
            "matched_text": res.matched_text,
            "explanation": res.explanation,
        })

    total = len(results)
    grounded_pct = (verified_count / total * 100) if total > 0 else 0.0

    print("=" * 72)
    print("  VERIFICATION SUMMARY")
    print("=" * 72)
    print(f"  Total fields evaluated : {total}")
    print(f"  Verified / Grounded    : {verified_count} ({grounded_pct:.1f}%)")
    print(f"  Ambiguous / Mismatched : {mismatch_count}")
    print(f"  Hallucinations         : {hallucination_count}")
    print("=" * 72)

    if output_path:
        out_payload = {
            "version": __version__,
            "document": str(pdf_path),
            "extraction_file": str(json_path),
            "summary": {
                "total": total,
                "verified": verified_count,
                "mismatched": mismatch_count,
                "hallucinations": hallucination_count,
                "grounded_percentage": round(grounded_pct, 2),
            },
            "results": serialized_results,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, ensure_ascii=False, indent=2)
        print(f"Verification report saved to: {output_path}")

    if strict and hallucination_count > 0:
        print(f"\nStrict mode enabled: {hallucination_count} hallucination(s) detected.", file=sys.stderr)
        return 2

    return 0


def main(argv: list[str] | None = None) -> None:
    """CLI main function."""
    if argv is None:
        argv = sys.argv[1:]

    parser = argparse.ArgumentParser(
        prog="tonerhound",
        description="TonerHound: Deterministic document evidence grounding & verification layer.",
    )
    parser.add_argument("--version", "-v", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command")

    # verify subcommand
    verify_parser = subparsers.add_parser("verify", help="Verify extracted JSON against PDF physical layout")
    verify_parser.add_argument("document", type=Path, help="Path to source PDF file")
    verify_parser.add_argument("extraction", type=Path, help="Path to extraction JSON file")
    verify_parser.add_argument(
        "--backend",
        choices=["pdfium", "liteparse"],
        default="pdfium",
        help="PDF parsing engine (default: pdfium)",
    )
    verify_parser.add_argument("--output", "-o", type=Path, default=None, help="Save structured verification report JSON")
    verify_parser.add_argument("--strict", action="store_true", help="Fail if any hallucination is detected")
    verify_parser.add_argument("--verbose", action="store_true", help="Print matched text and bounding boxes")

    # If first argument is a PDF file without explicit 'verify' command, allow:
    # tonerhound doc.pdf extraction.json
    if argv and not argv[0].startswith("-") and argv[0] not in ("verify", "benchmark", "help"):
        argv = ["verify"] + argv

    args = parser.parse_args(argv)

    if args.command == "verify":
        code = run_verification(
            pdf_path=args.document,
            json_path=args.extraction,
            backend=args.backend,
            output_path=args.output,
            strict=args.strict,
            verbose=args.verbose,
        )
        sys.exit(code)
    else:
        parser.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()
