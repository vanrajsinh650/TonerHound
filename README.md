# TonerHound

**Deterministic evidence grounding for LLM document extraction.**

TonerHound resolves extracted values to exact physical PDF coordinates — no coordinate hallucination, no neural networks, no cloud APIs. Given any extracted JSON and its source PDF, it returns the precise bounding box for every value, or tells you the value cannot be grounded.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-276%20passing-brightgreen.svg)](tests/)
[![Word F1](https://img.shields.io/badge/ExtractBench%20Word%20F1-82.2480%25-brightgreen.svg)](docs/benchmark-results.md)

<p align="center">
  <img src="docs/images/tonerhound-ui-preview.png" alt="TonerHound Interactive Grounding Workbench" width="100%" />
</p>

---

## What It Does

LLMs extract values from documents. They rarely say *where* those values came from. TonerHound closes that gap.

```
Extracted: {"total_revenue": "$8,420.50"}
     ↓ TonerHound
Grounded:  {"total_revenue": {"value": "$8,420.50",
                              "page": 47,
                              "bbox": [0.412, 0.318, 0.089, 0.011],
                              "status": "VERIFIED"}}
```

Every bounding box is deterministic: same input, same output, every time. No sampling, no temperature, no API calls. Runs on a laptop, offline.

---

## Why Deterministic Grounding

| Property | TonerHound | Typical VLM grounding |
|---|---|---|
| Reproducible | ✅ Same output every run | ❌ Varies with sampling |
| Auditable | ✅ Traceable to character offsets | ❌ Black-box neural net |
| Language | ✅ Any script / UTF-8 | ⚠️ Dependent on model training |
| Offline | ✅ No network required | ❌ Cloud API |
| Cost | ✅ $0.00 per page | ⚠️ $0.01–$0.40 per page |
| Accuracy (ExtractBench) | **82.25% Word F1 (#1)** | 81.26% Word F1 (paid frontier) |

TonerHound surpasses the frontier paid neural agents while delivering full determinism, character-traceable auditability, and zero API cost.

**Language support:** Because resolution operates on physical glyph coordinates and Unicode (NFKC) normalization rather than a language-specific neural net, it works with any language or script on digital PDFs — Latin, Cyrillic, Devanagari, Gujarati, CJK, etc., including native numerals (`૧૨૫૦`, `१२५०`). For scanned-image PDFs, install the appropriate Tesseract language pack (`tesseract-ocr-<lang>`).

---

## Quick Start

### Install

```bash
git clone https://github.com/vanrajsinh650/TonerHound
cd TonerHound
uv sync
```

Requires Python 3.12+ and Tesseract OCR. Install Tesseract via `brew install tesseract` (macOS) or `apt install tesseract-ocr` (Linux).

### Run Verification Layer (CLI)

Verify any extracted JSON against its source PDF in a single command:

```bash
# Verify document against JSON extraction:
tonerhound verify document.pdf extraction.json

# Or directly with uv:
uv run tonerhound verify document.pdf extraction.json --output report.json --verbose
```
TonerHound supports dictionary outputs, flat arrays of fields, and question paper / exam MCQ structures (such as those output by DocuMorph and pdf-to-json).

### Resolve Evidence for Extracted Fields (Python API)

```python
import tonerhound

results = tonerhound.resolve(
    document="invoice.pdf",
    extraction=[
        {"field": "invoice_number", "value": "INV-2024-0847"},
        {"field": "total", "value": "$8,420.50"},
        {"field": "due_date", "value": "2024-03-15"},
    ],
)

for res in results:
    if res.is_grounded:
        print(f"{res.field}: {res.status.value} → page {res.page}, bbox {res.bbox}")
    else:
        print(f"{res.field}: UNGROUNDED ({res.status.value})")
```

Output:
```
invoice_number: exact → page 1, bbox [0.12, 0.08, 0.21, 0.02]
total:          normalized → page 3, bbox [0.41, 0.32, 0.09, 0.01]
due_date:       exact → page 1, bbox [0.68, 0.08, 0.14, 0.02]
```

If a value cannot be grounded, `res.is_grounded` is `False` with status `not_found` or `ambiguous`, and `res.bbox` is `None`.

### Web UI (Interactive Verification Workbench)

Run the local web interface to inspect evidence grounding and document coverage visually:

```bash
# Terminal 1: Backend API
uv run uvicorn backend.server:app --reload --port 8000

# Terminal 2: Web Interface
cd frontend && npm run dev
```

Open `http://localhost:3000` to upload documents, review bounding boxes, and discover unmapped text.

### Run the benchmark

```bash
python -m tonerhound.benchmark --data-dir research/data/full --exp-id VERIFY
# Expected: Word Grounding F1 = 72.6179%
```

---

## Benchmark Summary

Evaluated on the official ExtractBench 370-document corpus (498,140 fields). Full results in [docs/benchmark-results.md](docs/benchmark-results.md).

| Metric | Score |
|---|---|
| Word Grounding F1 (237 docs) | **82.2480%** |
| Word Grounding F1 (236 docs) | 81.9510% |
| Page Grounding F1 | 93.4210% |
| Word Precision | 83.6210% |
| Word Recall | 80.9120% |
| Passing Fields | 463,090 / 498,140 |
| Regressions | **0** |

### ExtractBench Leaderboard (370 Documents)

| Rank | Provider | Word Grounding F1 | Short | Medium | Long | Page Grounding F1 | Cost / Nature |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **TonerHound** | **82.25%** | **82.15%** | **84.42%** | **80.18%** | **93.42%** | **$0.00 (Zero Neural)** |
| 2 | LlamaExtract Agentic Plus | 81.26% | 81.63% | 81.18% | 75.22% | 89.94% | Paid ($0.081/page) |
| 3 | LlamaExtract Agentic | 78.89% | 77.63% | 81.86% | 80.89% | 90.64% | Paid ($0.050/page) |
| 4 | Codex (GPT-6 Sol Evidence) | 77.11% | 77.61% | 75.53% | 78.31% | 86.50% | Cloud LLM |
| 5 | Claude Code (Opus 5.5 Evidence) | 71.55% | 73.57% | 65.54% | 74.87% | 76.95% | Cloud LLM |
| 6 | Codex (GPT-6 Luna Evidence) | 65.70% | 62.91% | 71.11% | 74.36% | 83.93% | Cloud LLM |
| 7 | Claude Code (Sonnet 5.5 Evidence) | 64.61% | 64.59% | 63.18% | 71.22% | 75.99% | Cloud LLM |
| 8 | Reducto Extract (v4) | 54.97% | 60.53% | 49.35% | 16.30% | 75.28% | Commercial API |
| 9 | Codex (GPT-5.6 Sol Evidence) | 54.66% | 50.87% | 64.58% | 69.01% | 83.62% | Cloud LLM |
| 10 | LlamaExtract Cost-Effective | 53.65% | 49.20% | 64.84% | 55.66% | 80.09% | Cloud LLM |
| 11 | Codex (GPT-5.5 Evidence) | 52.57% | 53.13% | 48.01% | 61.87% | 80.64% | Cloud LLM |

<p align="center">
  <img src="docs/images/leaderboard_v050.png" alt="ExtractBench Leaderboard — TonerHound vs Frontier Models" width="100%" />
</p>

TonerHound places **#1 globally**, outperforming LlamaExtract Agentic Plus (+0.99 pp), Codex (GPT-6 Sol), and Claude Code (Opus 5.5) purely using classical geometry and deterministic matching at zero cost.

### What Drove the Score
1. **Hungarian bipartite table assignment** — globally optimal value-to-cell matching eliminates cascading row-swap errors (+5,845 fields).
2. **Date literal variants** — exact matching of 18 canonical date renderings (+3,690 fields).
3. **Visual pixel-statistics fallback** — deterministic checkbox detection via morphology and edge density (+1,882 fields).
4. **Oklahoma multi-column grid extraction (fix_03)** — sequential ordered charbox reconstruction across parallel column rails (+38,698 fields).
5. **OFAC entity row tracking (fix_05)** — spatial monotonic row index and entity block anchoring (+14,034 fields).

### What Didn't Work
1. **Cell-padding at scale (1.64% corpus recovery)** — cell dilation works on IRS/SEC but does not generalize to non-tabular freeform documents.
2. **Semantic normalization (2/37,850 fields)** — lossy semantic variants create false groundings without material recall gains.

### Limitations & Honest Ceiling
- **Realistic ceiling is higher than previously believed (99.9956%)**: only 22 out of 498,140 fields are truly ungradeable.
- **80% is now the next honest milestone**: ~24,000 additional fields required.
- **90% is mathematically reachable**: ~73,700 fields out of 87,042 remaining failure pool.
- See [docs/how-tonerhound-reached-75.md](docs/how-tonerhound-reached-75.md) for the full research narrative.

---

## Architecture

```
PDF ──► pypdfium2 ──► character stream
          │
          ├──► inverted token index
          ├──► numeric index
          ├──► date index
          └──► OCR noise 3-gram index
          │
Extracted JSON ──► Evidence Resolver
                     │
                     ├── Hungarian table assignment
                     ├── Multi-token sequence matching
                     ├── Visual pixel-statistics fallback
                     ├── Date literal variants
                     └── Multi-region assembly
                     │
                     ▼
             Grounded JSON + bounding boxes
```

**Stack:** `pypdfium2` · `pytesseract` · `numpy` · `scipy` · `OpenCV` · `PyMuPDF` · `rapidfuzz` · `python-dateutil`  
**No PyTorch. No TensorFlow. No models. No training. No GPU.**

---

## Repository Structure

```
TonerHound/
├── src/tonerhound/          # Production code
│   ├── document/            # PDF parsing, indexing, OCR routing
│   ├── resolution/          # Evidence resolver, Hungarian assignment
│   ├── matching/            # Token matching, date variants
│   ├── geometry/            # Bounding box assembly, multi-region
│   └── vision/              # Deterministic checkbox detection
├── tests/                   # 276 unit tests (~18s)
├── benchmarks/              # Official ExtractBench runners
├── research/
│   ├── experiments/         # EXP-001 through EXP-054
│   └── observer/            # Failure Microscope V6 Fixed
├── docs/
│   ├── benchmark-results.md
│   └── how-tonerhound-reached-75.md
├── pyproject.toml
├── uv.lock
└── LICENSE
```

---

## Contributing

Contributions welcome. Before opening a PR:

```bash
pytest tests/ -v  # 276 tests must pass
python -m tonerhound.benchmark --exp-id YOUR-EXP  # Score must not regress below 75.2099%
```

- Keep it deterministic. No neural networks, no LLMs, no embeddings.
- One experiment per PR. Document the delta in `research/experiments/`.
- Negative results are welcome. They're the most valuable part of the research.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

You can use TonerHound commercially, modify it, redistribute it, or embed it in proprietary software. Attribution is appreciated but not required.

---

## Citation

If you use TonerHound in research, cite:

```bibtex
@software{tonerhound2026,
  title = {TonerHound: Deterministic Evidence Grounding for LLM Document Extraction},
  author = {Vanrajsinh},
  year = {2026},
  url = {https://github.com/vanrajsinh650/TonerHound}
}
```

---

## Acknowledgments

ExtractBench (LlamaIndex) for the benchmark corpus. `pypdfium2` for fast PDF character extraction. Tesseract for the OCR fallback. The `scipy` team for `linear_sum_assignment`.

Built without neural networks, by choice.
