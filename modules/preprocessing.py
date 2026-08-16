#modules/preprocessing.py
import os
from pdf2image import convert_from_path
from typing import List
from PIL import Image


class DocumentPreprocessor:
    """
    Handles document preprocessing:
    - Converts PDF into page-level images
    - Standardises image format
    """

    def __init__(self, dpi: int = 300):
        self.dpi = dpi

    def pdf_to_images(self, pdf_path: str, output_folder: str) -> List[str]:
        """
        Converts PDF into page images.
        Args:
            pdf_path (str): Path to input PDF
            output_folder (str): Folder to save processed page images
        Returns:
            List[str]: Paths to saved page images
        """

        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        print(f"[INFO] Converting PDF to images: {pdf_path}")

        pages = convert_from_path(pdf_path, dpi=self.dpi)

        image_paths = []

        for i, page in enumerate(pages):
            image_path = os.path.join(output_folder, f"page_{i+1}.png")

            # RGB format
            page = page.convert("RGB")

            page.save(image_path, "PNG")
            image_paths.append(image_path)

        print(f"[INFO] Converted {len(image_paths)} pages.")

        return image_paths