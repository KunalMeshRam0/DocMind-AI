import easyocr
from PIL import Image

# Initialize EasyOCR once so it can be reused for every uploaded receipt.
reader = easyocr.Reader(['en'], gpu=False)

# Ignore unwanted watermark text that appears in the sample dataset.
IGNORE_WORDS = {
    "tan woon yann",
    "tan woon",
    "woon yann",
}


# Convert bounding box coordinates into the 0–1000 format
# expected by the LayoutLMv3 model.
def normalize_box(box, width, height):
    return [
        int(1000 * box[0] / width),
        int(1000 * box[1] / height),
        int(1000 * box[2] / width),
        int(1000 * box[3] / height),
    ]


# Perform OCR on the receipt image and prepare the extracted
# words along with their normalized bounding boxes.
def extract_ocr(image_path):

    image = Image.open(image_path)

    width, height = image.size

    results = reader.readtext(image_path)

    words = []
    boxes = []

    for result in results:

        bbox = result[0]
        text = result[1].strip()

        # Skip unwanted watermark text and noisy OCR results.
        if text.lower() in IGNORE_WORDS:
            continue

        if len(text) <= 1:
            continue

        x1 = min([p[0] for p in bbox])
        y1 = min([p[1] for p in bbox])

        x2 = max([p[0] for p in bbox])
        y2 = max([p[1] for p in bbox])

        words.append(text)

        boxes.append(
            normalize_box(
                [x1, y1, x2, y2],
                width,
                height
            )
        )

    return words, boxes