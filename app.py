# app.py
import streamlit as st
import os
import json
from PIL import Image, ImageDraw
from dotenv import load_dotenv

load_dotenv()

from modules.preprocessing import DocumentPreprocessor
from modules.ocr_layout import OCRLayoutExtractor
from utils.bbox_utils import normalize_bboxes
from modules.doc_qa import DocumentQAEngine
from modules.llm_synthesis import AnswerSynthesizer

# --- UI Configuration ---
st.set_page_config(page_title="Multimodal Document QA", layout="wide")
st.title("Multimodal Knowledge Extraction System")
st.markdown("Upload one or more technical documents and ask questions across them.")

# --- Session State Initialization ---
if "corpus_data" not in st.session_state:
    st.session_state.corpus_data = None
if "qa_engine" not in st.session_state:
    st.session_state.qa_engine = None


# --- Load AI Model (cached so it only loads once) ---
@st.cache_resource
def load_model():
    return DocumentQAEngine("rubentito/layoutlmv3-base-mpdocvqa")


with st.spinner("Loading AI Model (this happens once)..."):
    if st.session_state.qa_engine is None:
        st.session_state.qa_engine = load_model()

# --- Document Upload & Processing ---
st.sidebar.header("1. Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload Technical PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    os.makedirs("data", exist_ok=True)
    os.makedirs("output/images", exist_ok=True)
    os.makedirs("output/cache", exist_ok=True)

    if st.sidebar.button("Process Documents"):

        with st.spinner("Processing document(s)..."):

            corpus_data = {}
            preprocessor = DocumentPreprocessor(dpi=300)
            ocr_extractor = OCRLayoutExtractor(lang="eng")

            for uploaded_file in uploaded_files:

                doc_name = uploaded_file.name.replace(".pdf", "")
                pdf_path = os.path.join("data", uploaded_file.name)

                with open(pdf_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                doc_image_folder = os.path.join("output/images", doc_name)
                os.makedirs(doc_image_folder, exist_ok=True)

                cache_file = os.path.join("output/cache", f"{doc_name}_cache.json")

                if os.path.exists(cache_file):
                    st.sidebar.info(f"Loaded cached data for: {doc_name}")
                    with open(cache_file, "r") as f:
                        cached_pages = json.load(f)

                    # Reconstruct full image paths from cache keys.
                    # Handles both old caches (full path keys) and new caches (filename-only keys)
                    document_pages = {}
                    for page_key, page_data in cached_pages.items():
                        if os.path.isabs(page_key) or os.sep in page_key:
                            # Old cache format — key is already a full or relative path
                            full_path = page_key
                        else:
                            # New cache format — key is just the filename
                            full_path = os.path.join(doc_image_folder, page_key)
                        document_pages[full_path] = page_data

                else:
                    st.sidebar.info(
                        f"Running OCR on: {doc_name} (this may take a moment)"
                    )
                    image_paths = preprocessor.pdf_to_images(pdf_path, doc_image_folder)
                    document_pages = {}
                    cache_pages = {}

                    for img_path in image_paths:
                        tokens = ocr_extractor.extract(img_path)
                        if not tokens:
                            continue

                        words = [t["text"] for t in tokens]
                        normalized_boxes = normalize_bboxes(tokens, img_path)

                        page_data = {"words": words, "boxes": normalized_boxes}

                        # Full path key for in-memory use
                        document_pages[img_path] = page_data
                        # Filename-only key for cache (path-independent)
                        cache_pages[os.path.basename(img_path)] = page_data

                    with open(cache_file, "w") as f:
                        json.dump(cache_pages, f)

                corpus_data[doc_name] = document_pages

            st.session_state.corpus_data = corpus_data
            st.sidebar.success("All documents processed successfully!")

# --- Question Answering Interface ---
if st.session_state.corpus_data:

    st.header("2. Ask Questions")
    question = st.text_input("Enter your query about the document repository:")

    if st.button("Search") and question:

        with st.spinner("Searching across all documents..."):

            all_scored_pages = []

            for doc_name, doc_pages in st.session_state.corpus_data.items():
                for img_path, page_data in doc_pages.items():
                    words = page_data["words"]
                    boxes = page_data["boxes"]

                    if not words:
                        continue

                    answer, confidence, target_box = \
                        st.session_state.qa_engine.extract_answer(
                            img_path, question, words, boxes
                        )

                    all_scored_pages.append({
                        "doc_name": doc_name,
                        "img_path": img_path,
                        "confidence": confidence,
                        "raw_answer": answer,
                        "target_box": target_box,
                        "words": words
                    })

            # Sort by confidence, highest first
            all_scored_pages.sort(key=lambda x: x["confidence"], reverse=True)

            threshold = 7.0
            valid_pages = [
                p for p in all_scored_pages if p["confidence"] >= threshold
            ]

            st.divider()

            if valid_pages:
                top_pages = valid_pages[:4]
                combined_text = ""
                top_images = []

                # Build combined text and highlighted images from top pages
                for i, p in enumerate(top_pages):
                    combined_text += (
                        f"\n--- Text from {p['doc_name']}, "
                        f"Page {os.path.basename(p['img_path'])} ---\n"
                    )
                    combined_text += " ".join(p["words"])

                    # Draw highlight box on the source page image
                    img_obj = Image.open(p["img_path"]).convert("RGBA")

                    if p["target_box"]:
                        w, h = img_obj.size
                        nx0, ny0, nx1, ny1 = p["target_box"]
                        x0 = nx0 * w / 1000
                        y0 = ny0 * h / 1000
                        x1 = nx1 * w / 1000
                        y1 = ny1 * h / 1000

                        overlay = Image.new(
                            "RGBA", img_obj.size, (255, 255, 255, 0)
                        )
                        draw = ImageDraw.Draw(overlay)
                        draw.rectangle(
                            ((x0, y0), (x1, y1)),
                            fill=(255, 0, 0, 60),
                            outline="red",
                            width=3
                        )
                        img_obj = Image.alpha_composite(img_obj, overlay)

                    img_obj = img_obj.convert("RGB")
                    top_images.append(img_obj)

                # --- GEMINI SYNTHESIS WITH FALLBACK ---
                api_key = os.getenv("GEMINI_API_KEY")
                synthesis_used = False

                if not api_key:
                    st.warning(
                        "GEMINI_API_KEY not found in .env file. "
                        "Showing raw LayoutLMv3 extraction instead."
                    )
                else:
                    with st.spinner(
                        "Synthesizing final answer (analyzing text and images)..."
                    ):
                        try:
                            synthesizer = AnswerSynthesizer(api_key=api_key)
                            final_answer = synthesizer.synthesize(
                                question, combined_text, images=top_images
                            )
                            synthesis_used = True

                        except Exception as e:
                            st.warning(
                                f"LLM synthesis unavailable ({e}). "
                                "Showing raw LayoutLMv3 extraction instead."
                            )

                # Display answer — synthesized if Gemini worked, raw if it didn't
                st.subheader("Synthesized Answer" if synthesis_used else "Extracted Answer")

                if synthesis_used:
                    st.success(final_answer)
                else:
                    # Fallback: show the best raw extraction from LayoutLMv3
                    st.info(top_pages[0]["raw_answer"])
                    st.caption(
                        "This answer was extracted directly by LayoutLMv3 "
                        "without LLM synthesis. Internet connection may be unavailable."
                    )

                # Evidence is always shown regardless of whether synthesis worked
                st.subheader("Supporting Evidence Analyzed")
                st.markdown(
                    "The answer was retrieved from the following pages:"
                )

                for i, p in enumerate(top_pages):
                    with st.expander(
                        f"Evidence {i + 1}: {p['doc_name']} — "
                        f"{os.path.basename(p['img_path'])} "
                        f"(Retrieval Score: {p['confidence']:.2f})",
                        expanded=(i == 0)
                    ):
                        st.caption(
                            f"**Raw LayoutLMv3 Extraction:** "
                            f"'{p['raw_answer']}'"
                        )
                        st.image(top_images[i], width=700)

            else:
                highest_score = (
                    all_scored_pages[0]["confidence"]
                    if all_scored_pages else 0
                )
                st.warning(
                    "Could not find a highly confident answer to that question "
                    "in the provided documents."
                )
                st.caption(
                    f"Highest Model Confidence Score found was: {highest_score:.2f} "
                    f"(Required: {threshold}). "
                    "Try rephrasing your question, or check that the answer "
                    "exists in the uploaded documents."
                )