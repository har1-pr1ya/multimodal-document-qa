#utils/bbox_utils.py
from typing import List
from PIL import Image


def normalize_bboxes(tokens: List[dict], image_path: str) -> List[List[int]]:
    """
    Normalize bounding boxes to 0–1000 scale required by LayoutLMv3.
    """

    image = Image.open(image_path)
    width, height = image.size

    normalized_boxes = []

    for token in tokens:
        x1, y1, x2, y2 = token["bbox"]

        normalized_box = [
            int(1000 * x1 / width),
            int(1000 * y1 / height),
            int(1000 * x2 / width),
            int(1000 * y2 / height),
        ]

        normalized_boxes.append(normalized_box)

    return normalized_boxes