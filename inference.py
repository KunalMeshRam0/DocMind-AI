from transformers import AutoProcessor, AutoModelForTokenClassification

MODEL_NAME = "devashish-pisal/layoutlmv3-sroie-token-classification"

processor = AutoProcessor.from_pretrained(
    MODEL_NAME,
    apply_ocr=False
)

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME
)
# Display the entity labels that the model can recognize.
print(model.config.id2label)