# DocMind AI

> **Vision-Language Powered Receipt Information Extraction using LayoutLMv3 and EasyOCR**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](<https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg>)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co/docs/transformers)
[![Streamlit](<https://img.shields.io/badge/Streamlit-Web%20Application-ff4b4b.svg>)](https://streamlit.io/)

A live demonstration of the application is available at:
https://docmind-ai-n6zdryxxk3ydy7blngmw5b.streamlit.app/

## Overview

DocMind AI is a document intelligence application that extracts structured information from receipt images using LayoutLMv3. It combines OCR, spatial document understanding and token classification to extract company name, address, date and total amount from receipts.

## Features

- LayoutLMv3-based document understanding
- EasyOCR text extraction
- JSON output
- Streamlit interface
- End-to-end inference pipeline

## Architecture

```text
Receipt Image
      │
      ▼
 EasyOCR
      │
Text + Bounding Boxes
      │
      ▼
LayoutLMv3
      │
      ▼
Post Processing
      │
      ▼
Structured JSON
```

## Repository Structure

```text
DocMind-AI/
├── app.py
├── predict.py
├── ocr.py
├── utils.py
├── requirements.txt
├── sample_receipts/
└── README.md
```

## Technology Stack

| Component | Technology |
| --------- | ---------- |
| Language  | Python     |
| Framework | PyTorch    |
| Model     | LayoutLMv3 |
| OCR       | EasyOCR    |
| UI        | Streamlit  |

## Installation

```bash
git clone https://github.com/KunalMeshRam0/DocMind-AI.git
cd DocMind-AI
pip install -r requirements.txt
streamlit run app.py
```

## Sample Output

```json
{
  "company":"BOOK TA_K",
  "date":"20/11/2017",
  "total":"39.80"
}
```

## Limitations

- Receipt-focused
- OCR quality dependent
- English receipts

## Future Work

- Invoice support
- Multilingual OCR
- Batch processing
- REST API
- Docker

## References

- LayoutLMv3
- Hugging Face Transformers
- EasyOCR
- PyTorch

## License

MIT
