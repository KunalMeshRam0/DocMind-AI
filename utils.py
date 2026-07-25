import cv2
from PIL import Image


# Load the input image and convert it from OpenCV's BGR format
# to RGB before passing it to the document processing pipeline.
def load_image(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image


# Convert bounding box coordinates into the 0–1000 scale
# required by the LayoutLMv3 model.
def normalize_box(box, width, height):

    return [
        int(1000 * box[0] / width),
        int(1000 * box[1] / height),
        int(1000 * box[2] / width),
        int(1000 * box[3] / height),
    ]