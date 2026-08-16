# main.py
import os
from modules.preprocessing import DocumentPreprocessor
from modules.ocr_layout import OCRLayoutExtractor
from utils.bbox_utils import normalize_bboxes
from modules.doc_qa import DocumentQAEngine


def run_system():
    # 1. Setup paths
    pdf_path = "data/sample.pdf"
    output_folder = "output/images/sample"

    if not os.path.exists(pdf_path):
        print(f"[ERROR] Please place a technical PDF at: {pdf_path}")
        return

    os.makedirs(output_folder, exist_ok=True)

    # 2. Document Preprocessing Module
    print("\n--- Step 1: Preprocessing ---")
    preprocessor = DocumentPreprocessor(dpi=300)
    image_paths = preprocessor.pdf_to_images(pdf_path, output_folder)

    # 3. OCR and Layout Extraction Module
    print("\n--- Step 2: Extracting Text and Layouts ---")
    ocr_extractor = OCRLayoutExtractor(lang="eng")

    document_data = {}

    for img_path in image_paths:
        tokens = ocr_extractor.extract(img_path)
        if not tokens:
            continue

        words = [t["text"] for t in tokens]
        normalized_boxes = normalize_bboxes(tokens, img_path)

        # Store with just the filename as key for portability
        page_key = os.path.basename(img_path)
        document_data[img_path] = {
            "words": words,
            "boxes": normalized_boxes
        }
        print(f"[INFO] Extracted {len(words)} tokens from {page_key}")

    if not document_data:
        print("[ERROR] No text could be extracted from the document.")
        return

    # 4. Load QA Model
    print("\n--- Step 3: Loading AI Model ---")
    qa_engine = DocumentQAEngine()

    # 5. Ask a question
    print("\n--- Step 4: Question Answering ---")
    question = "What is the main objective of this project?"

    answer, source_page, confidence = qa_engine.answer_over_document(
        question, document_data
    )

    # 6. Output Presentation
    print("\n" + "=" * 50)
    print("FINAL RESULT")
    print("=" * 50)
    print(f"Question:   {question}")
    print(f"Answer:     {answer}")
    print(f"Confidence: {confidence:.2f}")
    if source_page:
        print(f"Evidence:   Found on {os.path.basename(source_page)}")
    print("=" * 50)


if __name__ == "__main__":
    run_system()