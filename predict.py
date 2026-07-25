import json
import re
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForTokenClassification
from ocr import extract_ocr

# Load the fine-tuned LayoutLMv3 model used for receipt entity extraction.
MODEL_NAME = "devashish-pisal/layoutlmv3-sroie-token-classification"

print("Loading LayoutLMv3 model...")

processor = AutoProcessor.from_pretrained(
    MODEL_NAME,
    apply_ocr=False
)

model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
model.eval()

print("Model Loaded!")


# Clean the extracted entities by removing unnecessary prefixes,
# currency symbols and extra whitespace.
def clean_results(results):

    if "date" in results:
        results["date"] = (
            results["date"]
            .replace("BILL DATE :", "")
            .replace("DATE :", "")
            .replace("BILL DATE", "")
            .replace("DATE", "")
            .strip(": ")
            .strip()
        )

    if "total" in results:
        results["total"] = (
            results["total"]
            .replace("RM", "")
            .replace("$", "")
            .strip()
        )

    for key in results:
        results[key] = " ".join(results[key].split())

    return results


# Use regular expressions to recover the date in case
# the model fails to identify it correctly.
def extract_date_from_ocr(words):

    text = " ".join(words)

    patterns = [
        r"\b\d{2}/\d{2}/\d{4}\b",
        r"\b\d{2}-\d{2}-\d{4}\b",
        r"\b\d{4}-\d{2}-\d{2}\b",
        r"\b\d{2}/\d{2}/\d{2}\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)

        if match:
            return match.group()

    return None


# Complete document understanding pipeline:
# OCR → LayoutLMv3 → Entity Extraction → Post-processing
def predict(image_path):

    image = Image.open(image_path).convert("RGB")

    words, boxes = extract_ocr(image_path)

    if len(words) == 0:
        return {}

    encoding = processor(
        image,
        words,
        boxes=boxes,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    # Run inference without computing gradients for faster prediction.
    with torch.no_grad():
        outputs = model(**encoding)

    predictions = outputs.logits.argmax(-1)[0]

    word_ids = encoding.word_ids(batch_index=0)

    entities = {}

    previous_word = None

    for token_idx, word_id in enumerate(word_ids):

        if word_id is None:
            continue

        label = model.config.id2label[
            predictions[token_idx].item()
        ]

        if label == "O":
            continue

        word = words[word_id]

        # LayoutLM may split a single word into multiple tokens.
        # Keep only the first occurrence to avoid duplicate predictions.
        if word == previous_word:
            continue

        previous_word = word

        entity = label.split("-")[-1].lower()

        if entity not in entities:
            entities[entity] = []

        entities[entity].append(word)

    # Merge tokens belonging to the same entity into readable text.
    final = {}

    for key, value in entities.items():
        final[key] = " ".join(value)

    final = clean_results(final)

    # Use regex as a fallback when the model misses the receipt date.
    detected_date = extract_date_from_ocr(words)

    if detected_date:
        if (
            "date" not in final
            or final["date"] == ""
            or len(final["date"]) < 8
        ):
            final["date"] = detected_date

    # Apply simple business rules to improve company name extraction.
    company_keywords = [
        "SDN",
        "BHD",
        "LTD",
        "LIMITED",
        "PVT",
        "PRIVATE",
        "ENTERPRISE",
        "TRADING",
        "STORE",
        "SHOP",
        "MART",
        "DECO",
        "PHARMACY",
        "RESTAURANT",
        "CAFE",
        "HOTEL"
    ]

    company = None

    for word in words[:12]:

        upper = word.upper()

        if any(x in upper for x in [
            "JALAN",
            "TAMAN",
            "TEL",
            "FAX",
            "NO.",
            "NO:",
            "RECEIPT",
            "CASHIER"
        ]):
            continue

        if re.search(r"\d{2}/\d{2}/\d{4}", word):
            continue

        if re.fullmatch(r"[0-9\s\-\(\)\.]+", word):
            continue

        # Give preference to words that resemble business names.
        if any(k in upper for k in company_keywords):
            company = word
            break

    if company:
        final["company"] = company

    return final


# Run a sample prediction when this file is executed directly.
if __name__ == "__main__":

    result = predict("sample_receipts/sample.jpg")

    print("\n========== RESULT ==========\n")

    print(json.dumps(result, indent=4))