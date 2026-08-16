# Multimodal Document Question Answering

A multimodal document question-answering system for extracting and interpreting information from technical PDF documents. The system combines PDF preprocessing, OCR, document layout analysis, LayoutLMv3-based Document VQA, evidence localization, and vision-language model synthesis to generate answers with supporting visual evidence.

## Overview

The system allows users to upload one or more technical PDF documents and ask natural-language questions about their contents.

The processing pipeline is:

```text
Technical PDF Documents
        ↓
PDF-to-Image Conversion
        ↓
Tesseract OCR
        ↓
Word-Level Text & Bounding Boxes
        ↓
LayoutLMv3 Document VQA
        ↓
Relevant Page and Answer Span Selection
        ↓
Evidence Bounding-Box Highlighting
        ↓
Text + Page Images
        ↓
Gemini 2.5 Flash
        ↓
Synthesized Answer + Supporting Evidence
```

## Key Features

* Multiple technical PDF document upload
* PDF page preprocessing and image conversion
* Word-level OCR using Tesseract
* Layout-aware document understanding using LayoutLMv3
* Answer span extraction from document pages
* Bounding-box localization of extracted answers
* Confidence-based ranking of relevant pages
* Multimodal answer synthesis using Gemini 2.5 Flash
* Visual evidence highlighting
* Fallback to direct LayoutLMv3 extraction when LLM synthesis is unavailable
* Evaluation using Exact Match and token-level F1

## Technology Stack

* **Programming Language:** Python
* **Document Processing:** pdf2image, Pillow
* **OCR:** Tesseract OCR, pytesseract
* **Document Understanding:** LayoutLMv3
* **Deep Learning:** PyTorch, Hugging Face Transformers
* **Vision-Language Model:** Gemini 2.5 Flash
* **Web Interface:** Streamlit
* **Configuration:** python-dotenv

## Project Structure

```text
multimodal-document-qa/
│
├── app.py
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── data/
│   └── README.md
│
├── evaluation/
│   ├── evaluate.py
│   ├── test_set.json
│   └── results.json
│
├── modules/
│   ├── doc_qa.py
│   ├── llm_synthesis.py
│   ├── ocr_layout.py
│   └── preprocessing.py
│
└── utils/
    └── bbox_utils.py
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/multimodal-document-qa.git
cd multimodal-document-qa
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install system dependencies

The project requires:

* **Tesseract OCR**
* **Poppler** for PDF-to-image conversion

On Ubuntu:

```bash
sudo apt update
sudo apt install tesseract-ocr poppler-utils
```

## Configuration

Create a `.env` file in the project root based on `.env.example`:

```text
GEMINI_API_KEY=your_gemini_api_key
```

The API key is used for Gemini-based multimodal answer synthesis.

**Do not commit the `.env` file or API keys to the repository.**

## Running the Application

Start the Streamlit application with:

```bash
streamlit run app.py
```

The application provides a web interface where users can:

1. Upload one or more technical PDF documents.
2. Process the documents using OCR and layout analysis.
3. Enter a natural-language question.
4. Retrieve relevant document pages.
5. View highlighted supporting evidence.
6. Receive a synthesized answer based on the retrieved text and page images.

## Command-Line Pipeline

The `main.py` script provides a simpler command-line demonstration of the document preprocessing, OCR, and LayoutLMv3 question-answering pipeline.

```bash
python main.py
```

## Evaluation

The LayoutLMv3 document question-answering component was evaluated using a test set of **25 factual questions** against a technical project document.

| Metric         | Result |
| -------------- | -----: |
| Test Questions |     25 |
| Exact Match    |  68.0% |
| Token-level F1 |  70.0% |

The evaluation measures the answer extraction component rather than the final Gemini-generated response.

The test set and detailed per-question results are available in:

```text
evaluation/test_set.json
evaluation/results.json
```

## Limitations

The current system may experience difficulties with:

* OCR-sensitive numerical values
* Complex document layouts
* Visually ambiguous regions
* Similar or closely located text regions
* Questions whose answers are distributed across complex page structures
* Documents with poor image quality

Evaluation results also indicate that numerical values and technical terminology can sometimes be incorrectly extracted or localized.

## Future Improvements

Potential improvements include:

* More robust OCR and layout analysis
* Improved retrieval and answer ranking
* Better handling of tables and complex document structures
* Improved numerical and terminology extraction
* Larger and more diverse evaluation datasets
* More comprehensive evaluation of multimodal answer synthesis

## Project Status

Academic project / research prototype.
