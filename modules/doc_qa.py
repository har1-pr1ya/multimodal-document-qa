# modules/doc_qa.py
import torch
from transformers import LayoutLMv3Processor, LayoutLMv3ForQuestionAnswering
from PIL import Image


class DocumentQAEngine:
    """
    Neural QA Engine using a fine-tuned LayoutLMv3 model for Document VQA.
    Performs layout-aware span prediction and returns bounding box coordinates
    for answer highlighting.
    """

    def __init__(self, model_name="rubentito/layoutlmv3-base-mpdocvqa"):
        print(f"[INFO] Loading fine-tuned LayoutLMv3 QA model: {model_name}...")

        # Try loading from local cache first, fall back to downloading if not cached
        try:
            self.processor = LayoutLMv3Processor.from_pretrained(
                model_name,
                apply_ocr=False,
                local_files_only=True
            )
            self.model = LayoutLMv3ForQuestionAnswering.from_pretrained(
                model_name,
                local_files_only=True
            )
            print("[INFO] Loaded model from local cache.")
        except Exception:
            print("[INFO] Local cache not found. Downloading model...")
            self.processor = LayoutLMv3Processor.from_pretrained(
                model_name,
                apply_ocr=False
            )
            self.model = LayoutLMv3ForQuestionAnswering.from_pretrained(
                model_name
            )

        self.model.eval()

    def extract_answer(self, image_path: str, question: str, words: list, boxes: list):
        """
        Takes a single page image, extracted text/boxes, and the user question.
        Predicts the exact answer span and returns the bounding box for highlighting.

        Args:
            image_path (str): Path to the page image
            question (str): Natural language question
            words (list): OCR-extracted word tokens
            boxes (list): Normalised bounding boxes (0-1000 scale)

        Returns:
            tuple: (answer_text, confidence_score, target_box)
                   target_box is [x0, y0, x1, y1] in 0-1000 scale, or None
        """
        image = Image.open(image_path).convert("RGB")

        try:
            encoding = self.processor(
                image,
                question,
                words,
                boxes=boxes,
                return_tensors="pt",
                truncation=True,
                padding="max_length",
                max_length=512
            )
        except ValueError:
            return "Error processing layout.", 0.0, None

        with torch.no_grad():
            outputs = self.model(**encoding)

        start_logits = outputs.start_logits
        end_logits = outputs.end_logits

        start_idx = start_logits.argmax(-1).item()
        end_idx = end_logits.argmax(-1).item()
        confidence = (
            start_logits[0, start_idx].item() +
            end_logits[0, end_idx].item()
        ) / 2

        if start_idx > end_idx:
            return "No confident answer found on this page.", confidence, None

        # Decode the answer span back into readable text
        answer_tokens = encoding.input_ids[0][start_idx: end_idx + 1]
        answer = self.processor.tokenizer.decode(
            answer_tokens, skip_special_tokens=True
        )
        answer = answer.replace("<s>", "").replace("</s>", "").strip()

        if not answer:
            return "No confident answer found on this page.", confidence, None

        # --- CALCULATE THE HIGHLIGHT BOUNDING BOX ---
        word_ids = encoding.word_ids(0)

        # Deduplicate word IDs while preserving order (one word can span many tokens)
        seen = set()
        span_word_ids = []
        for i in range(start_idx, end_idx + 1):
            wid = word_ids[i]
            if wid is not None and wid not in seen:
                seen.add(wid)
                span_word_ids.append(wid)

        target_box = None
        if span_word_ids:
            # Guard against word IDs that exceed the boxes list length (can happen after truncation)
            span_boxes = [boxes[wid] for wid in span_word_ids if wid < len(boxes)]

            if span_boxes:
                target_box = [
                    min(b[0] for b in span_boxes),
                    min(b[1] for b in span_boxes),
                    max(b[2] for b in span_boxes),
                    max(b[3] for b in span_boxes)
                ]

        return answer, confidence, target_box

    def answer_over_document(self, question: str, page_data: dict,
                             confidence_threshold: float = 5.0):
        """
        Iterates over all pages in a single document and returns the best answer.

        Args:
            question (str): Natural language question
            page_data (dict): { img_path: {"words": [...], "boxes": [...]} }
            confidence_threshold (float): Minimum confidence to accept an answer

        Returns:
            tuple: (best_answer, best_page_path, highest_confidence)
        """
        best_answer = "Sorry, I couldn't find an answer to that question."
        highest_confidence = -999.0
        best_page = None

        print(f"\n[INFO] Searching for answer to: '{question}'")

        for img_path, data in page_data.items():
            words = data.get("words", [])
            boxes = data.get("boxes", [])

            if not words:
                continue

            answer, confidence, _ = self.extract_answer(
                img_path, question, words, boxes
            )

            if (confidence > highest_confidence and
                    answer not in (
                        "No confident answer found on this page.",
                        "Error processing layout."
                    )):
                highest_confidence = confidence
                best_answer = answer
                best_page = img_path
                print(f"[INFO] New best answer on {img_path} "
                      f"(confidence: {confidence:.2f}): {answer}")

        if highest_confidence < confidence_threshold:
            print(f"[INFO] Best confidence {highest_confidence:.2f} "
                  f"below threshold {confidence_threshold}. No answer returned.")
            return (
                "I could not find a relevant answer in this document.",
                None,
                highest_confidence
            )

        return best_answer, best_page, highest_confidence