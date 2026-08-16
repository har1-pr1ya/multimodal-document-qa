"""
evaluate.py
-----------
Evaluation script for the Multimodal Knowledge Extraction System.
Runs 25 factual questions from test_set.json against the document,
then reports per-question results and overall Exact Match + Token F1.

Usage:
    python evaluation/evaluate.py

Make sure report.pdf has already been processed by the app once
(so the cache exists), OR place report.pdf in data/ and this script
will run OCR automatically.
"""

import os
import sys
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.preprocessing import DocumentPreprocessor
from modules.ocr_layout import OCRLayoutExtractor
from modules.doc_qa import DocumentQAEngine
from utils.bbox_utils import normalize_bboxes

# ──────────────────────────────────────────────
# CONFIG 
# ──────────────────────────────────────────────
PDF_PATH        = "data/report.pdf"
IMAGE_FOLDER    = "output/images/report"
CACHE_FILE      = "output/cache/report_cache.json"
TEST_SET_PATH   = "evaluation/test_set.json"
RESULTS_PATH    = "evaluation/results.json"
# ──────────────────────────────────────────────


def normalize(text: str) -> str:
    """Lowercase, strip, collapse whitespace."""
    return " ".join(text.lower().strip().split())


def exact_match(pred: str, gold: str) -> int:
    return int(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()
    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def load_or_build_page_data() -> dict:
    """
    Returns {img_path: {"words": [...], "boxes": [...]}} for all pages.
    Loads from cache if available, otherwise runs OCR from scratch.
    """
    if os.path.exists(CACHE_FILE):
        print(f"[INFO] Loading OCR data from cache: {CACHE_FILE}")
        with open(CACHE_FILE, "r") as f:
            cached = json.load(f)

        page_data = {}
        for key, val in cached.items():
            # Support both old (full path) and new (filename-only) cache formats
            if os.path.isabs(key) or os.sep in key:
                full_path = key
            else:
                full_path = os.path.join(IMAGE_FOLDER, key)
            page_data[full_path] = val
        return page_data

    # No cache — run the full preprocessing + OCR pipeline
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(
            f"PDF not found at '{PDF_PATH}'. "
            "Place report.pdf in the data/ folder and try again."
        )

    print("[INFO] No cache found. Running OCR pipeline (this may take a few minutes)...")
    os.makedirs(IMAGE_FOLDER, exist_ok=True)
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)

    preprocessor   = DocumentPreprocessor(dpi=300)
    ocr_extractor  = OCRLayoutExtractor(lang="eng")

    image_paths = preprocessor.pdf_to_images(PDF_PATH, IMAGE_FOLDER)

    page_data   = {}
    cache_pages = {}

    for img_path in image_paths:
        tokens = ocr_extractor.extract(img_path)
        if not tokens:
            continue
        words   = [t["text"] for t in tokens]
        boxes   = normalize_bboxes(tokens, img_path)
        page_data[img_path]                          = {"words": words, "boxes": boxes}
        cache_pages[os.path.basename(img_path)]      = {"words": words, "boxes": boxes}

    with open(CACHE_FILE, "w") as f:
        json.dump(cache_pages, f)
    print(f"[INFO] Cache saved to {CACHE_FILE}")

    return page_data


def run_evaluation():
    # ── 1. Load test questions ────────────────────────────────────────────
    with open(TEST_SET_PATH, "r") as f:
        test_cases = json.load(f)
    print(f"[INFO] Loaded {len(test_cases)} test questions.\n")

    # ── 2. Load document pages ────────────────────────────────────────────
    page_data = load_or_build_page_data()
    print(f"[INFO] {len(page_data)} pages available for search.\n")

    # ── 3. Load QA model ──────────────────────────────────────────────────
    print("[INFO] Loading LayoutLMv3 QA model...")
    qa_engine = DocumentQAEngine("rubentito/layoutlmv3-base-mpdocvqa")
    print("[INFO] Model loaded.\n")

    # ── 4. Run each question ──────────────────────────────────────────────
    results     = []
    em_scores   = []
    f1_scores   = []

    header = f"{'ID':<4} {'EM':<4} {'F1':<6}  {'Gold':<20} {'Predicted':<30}  Question"
    print(header)
    print("─" * len(header))

    for case in test_cases:
        qid          = case["id"]
        question     = case["question"]
        gold         = case["gold_answer"]

        # Search across all pages, keep highest-confidence answer
        best_answer     = ""
        best_confidence = -999.0

        for img_path, data in page_data.items():
            words = data.get("words", [])
            boxes = data.get("boxes", [])
            if not words:
                continue

            pred, confidence, _ = qa_engine.extract_answer(
                img_path, question, words, boxes
            )

            if (confidence > best_confidence and
                    pred not in ("No confident answer found on this page.",
                                 "Error processing layout.")):
                best_confidence = confidence
                best_answer     = pred

        em = exact_match(best_answer, gold)
        f1 = token_f1(best_answer, gold)

        em_scores.append(em)
        f1_scores.append(f1)

        results.append({
            "id":           qid,
            "question":     question,
            "gold_answer":  gold,
            "predicted":    best_answer,
            "confidence":   round(best_confidence, 3),
            "exact_match":  em,
            "token_f1":     round(f1, 3)
        })

        # Print row — truncate long strings so table stays readable
        pred_display = (best_answer[:28] + "..") if len(best_answer) > 30 else best_answer
        gold_display = (gold[:18] + "..") if len(gold) > 20 else gold
        q_display    = (question[:55] + "..") if len(question) > 57 else question
        print(f"{qid:<4} {em:<4} {f1:<6.3f}  {gold_display:<20} {pred_display:<30}  {q_display}")

    # ── 5. Summary ────────────────────────────────────────────────────────
    mean_em = sum(em_scores) / len(em_scores) * 100
    mean_f1 = sum(f1_scores) / len(f1_scores) * 100

    print("\n" + "═" * 60)
    print("  EVALUATION SUMMARY")
    print("═" * 60)
    print(f"  Total questions : {len(test_cases)}")
    print(f"  Exact Match     : {mean_em:.1f}%  ({sum(em_scores)}/{len(em_scores)} correct)")
    print(f"  Token F1        : {mean_f1:.1f}%")
    print("═" * 60)

    # ── 6. Save full results to JSON ──────────────────────────────────────
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump({
            "summary": {
                "total":       len(test_cases),
                "exact_match": round(mean_em, 2),
                "token_f1":    round(mean_f1, 2)
            },
            "per_question": results
        }, f, indent=2)

    print(f"\n[INFO] Full results saved to {RESULTS_PATH}")
    print("[INFO] Done.")


if __name__ == "__main__":
    run_evaluation()