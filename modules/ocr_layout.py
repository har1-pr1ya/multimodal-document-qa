#modules/ocr_layout.py
import pytesseract
from PIL import Image
from typing import List, Dict


class OCRLayoutExtractor:
    """
    Extracts tokens and bounding boxes from document images using Tesseract OCR.
    """

    def __init__(self, lang: str = "eng"):
        self.lang = lang

    def extract(self, image_path: str) -> List[Dict]:
        """
        Performs OCR on image and extracts word-level bounding boxes.

        Args:
            image_path (str): Path to page image

        Returns:
            List[Dict]: List of tokens with bounding box info
        """

        image = Image.open(image_path)

        ocr_data = pytesseract.image_to_data(
            image,
            lang=self.lang,
            output_type=pytesseract.Output.DICT
        )

        tokens = []

        n_boxes = len(ocr_data['text'])

        for i in range(n_boxes):
            text = ocr_data['text'][i].strip()

            if text != "":
                x = ocr_data['left'][i]
                y = ocr_data['top'][i]
                w = ocr_data['width'][i]
                h = ocr_data['height'][i]

                tokens.append({
                    "text": text,
                    "bbox": [x, y, x + w, y + h]
                })

        return tokens