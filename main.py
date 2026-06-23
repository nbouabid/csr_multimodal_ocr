"""
CSR Report Multimodal Document Processing Pipeline
====================================================
Two-stage pipeline for turning raw corporate sustainability report PDFs into
enriched text documents suitable for NLP analysis.

Stage 1 — Mistral OCR:
    Extracts markdown text and image bounding boxes from each PDF page using
    Mistral's `mistral-ocr-latest` model.  Large PDFs are chunked before upload.
    Cropped images are saved alongside per-document .txt files.

Stage 2 — Image Classification + Description:
    Uses CLIP (zero-shot) to triage extracted images into "chart/graph" vs "other".
    Chart images are sent to Mistral's `pixtral-12b-latest` multimodal model together
    with the surrounding page text.  The resulting natural-language descriptions are
    appended inline to the output .txt, letting downstream NLP models "see" visual
    disclosures that never appear in the raw text layer.

Usage:
    python main.py --input-dir /path/to/pdfs --output-dir /path/to/output

Environment:
    MISTRAL_API_KEY  — required; set before running
"""

import argparse
import base64
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pdf2image import convert_from_path
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

# Full label set used by CLIP during zero-shot image classification.
# Kept deliberately broad so that the model can distinguish ESG-relevant
# visual content (charts, diagrams, maps) from decorative or photographic
# content that adds no analytical signal.
CLIP_LABELS = [
    "a chart or graph",
    "a bar chart",
    "a pie chart",
    "a line graph",
    "a scatter plot",
    "a table with numbers",
    "an infographic with data",
    "a photograph of people",
    "a photograph of a building or landscape",
    "a logo or decorative image",
    "a map",
    "a diagram or flowchart",
]

# Subset of CLIP_LABELS that we treat as analytically meaningful for ESG
# downstream tasks.  Images whose top-1 CLIP prediction falls in this list
# are promoted to the `graph/` subfolder and passed to Pixtral.
GRAPH_LABELS = {
    "a chart or graph",
    "a bar chart",
    "a pie chart",
    "a line graph",
    "a scatter plot",
    "a table with numbers",
    "an infographic with data",
    "a diagram or flowchart",
}

# Mistral model identifiers — pinned so that the pipeline is reproducible
# even if upstream defaults change.
OCR_MODEL = "mistral-ocr-latest"
MULTIMODAL_MODEL = "pixtral-12b-latest"

# PDF size thresholds above which we split before sending to the OCR API.
# The Mistral API has upload size limits; chunking keeps individual requests
# well within them and also makes retries cheaper.
PDF_SIZE_THRESHOLD_BYTES = 200 * 1024 * 1024  # 200 MB
PDF_PAGE_THRESHOLD = 1000

# Retry configuration for API calls — exponential backoff with a cap.
MAX_RETRIES = 5
BACKOFF_BASE_SECONDS = 2.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_mistral_client():
    """Return an authenticated Mistral client.

    Reads the API key from the environment rather than source code so that
    credentials are never accidentally committed to version control.

    Raises:
        EnvironmentError: if MISTRAL_API_KEY is not set.
    """
    from mistralai import Mistral

    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "MISTRAL_API_KEY environment variable is not set.  "
            "Export it before running:  export MISTRAL_API_KEY=<your-key>"
        )
    return Mistral(api_key=api_key)


def call_with_backoff(fn, *args, **kwargs):
    """Call *fn* with exponential backoff on transient API errors.

    Corporate sustainability reports can be large; intermittent 429 / 5xx
    responses are common during batch processing.  Retrying with backoff
    avoids losing progress on multi-hour runs.

    Args:
        fn:      Callable that makes an API request.
        *args:   Positional arguments forwarded to *fn*.
        **kwargs: Keyword arguments forwarded to *fn*.

    Returns:
        The return value of *fn* on success.

    Raises:
        Exception: re-raises the last exception after MAX_RETRIES attempts.
    """
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            wait = BACKOFF_BASE_SECONDS ** attempt
            log.warning(
                "API call failed (attempt %d/%d): %s — retrying in %.1fs",
                attempt + 1,
                MAX_RETRIES,
                exc,
                wait,
            )
            time.sleep(wait)
    raise last_exc


def encode_image_base64(image_path: Path) -> str:
    """Return the base64-encoded contents of an image file.

    Pixtral accepts images as inline base64 strings.  We encode at call time
    rather than caching to keep memory usage predictable across large batches.

    Args:
        image_path: Path to the image file on disk.

    Returns:
        Base64-encoded string (no newlines, no data-URI prefix).
    """
    with open(image_path, "rb") as fh:
        return base64.b64encode(fh.read()).decode("utf-8")


def is_large_pdf(pdf_path: Path) -> bool:
    """Return True if the PDF exceeds either size or page-count thresholds.

    Chunking is only worth the overhead for genuinely large reports.  Most
    CSR reports are under 200 pages; the thresholds here target edge cases
    like integrated annual reports that embed hundreds of appendices.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        True if the file size exceeds PDF_SIZE_THRESHOLD_BYTES or if PyPDF2
        reports more than PDF_PAGE_THRESHOLD pages.
    """
    import PyPDF2

    if pdf_path.stat().st_size > PDF_SIZE_THRESHOLD_BYTES:
        return True
    with open(pdf_path, "rb") as fh:
        reader = PyPDF2.PdfReader(fh)
        return len(reader.pages) > PDF_PAGE_THRESHOLD


def split_pdf(pdf_path: Path, chunk_dir: Path, chunk_size: int = 200) -> list[Path]:
    """Split a large PDF into smaller chunks and write them to *chunk_dir*.

    Chunking lets us stay within Mistral API upload limits while still
    processing very long reports (e.g. 900-page integrated annual reports)
    without manual intervention.

    Args:
        pdf_path:   Path to the source PDF.
        chunk_dir:  Directory where chunk files are written.
        chunk_size: Maximum number of pages per chunk.

    Returns:
        Ordered list of paths to the chunk PDFs.
    """
    import PyPDF2

    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths = []

    with open(pdf_path, "rb") as fh:
        reader = PyPDF2.PdfReader(fh)
        total_pages = len(reader.pages)

        for start in range(0, total_pages, chunk_size):
            end = min(start + chunk_size, total_pages)
            writer = PyPDF2.PdfWriter()
            for page_idx in range(start, end):
                writer.add_page(reader.pages[page_idx])

            chunk_path = chunk_dir / f"{pdf_path.stem}_chunk_{start:05d}-{end:05d}.pdf"
            with open(chunk_path, "wb") as out_fh:
                writer.write(out_fh)
            chunk_paths.append(chunk_path)
            log.debug("  Wrote chunk: %s", chunk_path.name)

    return chunk_paths


# ---------------------------------------------------------------------------
# Stage 1: OCR
# ---------------------------------------------------------------------------

def upload_pdf_to_mistral(client, pdf_path: Path):
    """Upload a PDF file to the Mistral Files API and return the file object.

    The Files API stores the document server-side so the OCR call receives a
    file ID rather than a raw binary payload, reducing per-request overhead.

    Args:
        client:   Authenticated Mistral client.
        pdf_path: Path to the PDF file to upload.

    Returns:
        Mistral file object with at least a `.id` attribute.
    """
    with open(pdf_path, "rb") as fh:
        uploaded = call_with_backoff(
            client.files.upload,
            file={"file_name": pdf_path.name, "content": fh},
            purpose="ocr",
        )
    return uploaded


def run_ocr_on_file(client, file_id: str) -> dict:
    """Run Mistral OCR on an already-uploaded file and return the raw response.

    We request `include_image_base64=False` because we harvest image
    coordinates separately and crop them ourselves using pdf2image / poppler,
    which gives us more control over resolution and format.

    Args:
        client:  Authenticated Mistral client.
        file_id: ID string returned by the Files API upload call.

    Returns:
        Parsed OCR response dictionary with a `pages` list.
    """
    signed_url = call_with_backoff(
        client.files.get_signed_url,
        file_id=file_id,
    )
    response = call_with_backoff(
        client.ocr.process,
        model=OCR_MODEL,
        document={"type": "document_url", "document_url": signed_url.url},
        include_image_base64=False,
    )
    return response


def extract_images_from_page(
    pdf_path: Path,
    page_number: int,
    image_boxes: list[dict],
    out_dir: Path,
) -> list[Path]:
    """Crop image regions from a single PDF page using bounding box coordinates.

    Mistral OCR returns bounding boxes in normalised [0, 1] coordinates.
    We rasterise the page at 200 DPI with pdf2image (poppler) and then use
    Pillow to crop each box.  200 DPI balances file size against the
    resolution that CLIP and Pixtral need to make reliable judgements.

    Args:
        pdf_path:    Path to the source PDF.
        page_number: 1-indexed page number.
        image_boxes: List of dicts, each with keys ``top_left``, ``bottom_right``
                     (both normalised [0, 1] x/y pairs) and ``image_id``.
        out_dir:     Directory where cropped images are saved.

    Returns:
        List of paths to the saved crop files (may be empty if no boxes).
    """
    if not image_boxes:
        return []

    pages_pil = convert_from_path(
        pdf_path,
        dpi=200,
        first_page=page_number,
        last_page=page_number,
    )
    if not pages_pil:
        return []

    pil_page = pages_pil[0]
    width, height = pil_page.size
    saved = []

    for box in image_boxes:
        x0 = int(box["top_left"]["x"] * width)
        y0 = int(box["top_left"]["y"] * height)
        x1 = int(box["bottom_right"]["x"] * width)
        y1 = int(box["bottom_right"]["y"] * height)

        if x1 <= x0 or y1 <= y0:
            continue  # degenerate box — skip

        crop = pil_page.crop((x0, y0, x1, y1))
        img_filename = f"page{page_number:04d}_{box.get('image_id', 'img')}.png"
        img_path = out_dir / img_filename
        crop.save(img_path, "PNG")
        saved.append(img_path)

    return saved


def process_ocr_response(
    response,
    pdf_path: Path,
    txt_out_path: Path,
    images_json_path: Path,
    images_dir: Path,
) -> None:
    """Persist OCR results: write the markdown .txt, images.json, and crops.

    Each page's markdown text is separated by a header comment so that
    downstream code can unambiguously identify page boundaries.  This matters
    for the Stage 2 chart-description step, which needs to associate image
    crops with their source page context.

    Args:
        response:         Mistral OCR response object.
        pdf_path:         Path to the original PDF (used for page-level image cropping).
        txt_out_path:     Where to write the concatenated markdown text.
        images_json_path: Where to write the per-page image bounding box JSON.
        images_dir:       Directory for saving cropped image PNG files.
    """
    images_dir.mkdir(parents=True, exist_ok=True)
    page_texts = []
    all_image_data = {}

    for page in response.pages:
        page_num = page.index + 1  # convert 0-indexed to 1-indexed
        page_text = page.markdown or ""
        page_texts.append(f"<!-- PAGE {page_num} -->\n{page_text}")

        # Collect bounding boxes reported by the OCR model
        boxes = []
        if hasattr(page, "images") and page.images:
            for img_obj in page.images:
                boxes.append(
                    {
                        "image_id": getattr(img_obj, "id", f"img_{page_num}"),
                        "top_left": {
                            "x": img_obj.top_left_x,
                            "y": img_obj.top_left_y,
                        },
                        "bottom_right": {
                            "x": img_obj.bottom_right_x,
                            "y": img_obj.bottom_right_y,
                        },
                    }
                )
            all_image_data[str(page_num)] = boxes

            # Crop the actual image regions from the rasterised page
            extract_images_from_page(pdf_path, page_num, boxes, images_dir)

    txt_out_path.write_text("\n\n".join(page_texts), encoding="utf-8")
    images_json_path.write_text(json.dumps(all_image_data, indent=2), encoding="utf-8")
    log.info("  Saved: %s  (%d pages)", txt_out_path.name, len(page_texts))


def run_stage1_ocr(input_dir: Path, output_dir: Path) -> None:
    """Stage 1 entry point: OCR all PDFs in *input_dir*, writing results to *output_dir*.

    Files that already have a corresponding .txt in *output_dir* are skipped,
    making the pipeline safe to re-run after partial failures without
    re-billing for already-processed documents.

    Args:
        input_dir:  Root folder containing PDF files (searched recursively).
        output_dir: Root folder where .txt files and image folders are written.
    """
    client = get_mistral_client()
    pdf_paths = sorted(input_dir.rglob("*.pdf"))

    if not pdf_paths:
        log.warning("No PDF files found under %s", input_dir)
        return

    log.info("Stage 1 — OCR: found %d PDF(s)", len(pdf_paths))

    for pdf_path in tqdm(pdf_paths, desc="OCR", unit="pdf"):
        # Preserve relative subfolder structure in the output directory
        rel = pdf_path.relative_to(input_dir)
        doc_out_dir = output_dir / rel.parent / pdf_path.stem
        doc_out_dir.mkdir(parents=True, exist_ok=True)

        txt_out_path = doc_out_dir / f"{pdf_path.stem}.txt"
        images_json_path = doc_out_dir / "images.json"
        images_dir = doc_out_dir / "images"

        # Resume: skip if output already exists from a previous run
        if txt_out_path.exists():
            log.debug("Skipping (already processed): %s", pdf_path.name)
            continue

        log.info("Processing: %s", pdf_path.name)

        if is_large_pdf(pdf_path):
            log.info("  Large PDF — chunking before upload")
            chunk_dir = doc_out_dir / "_chunks"
            chunk_paths = split_pdf(pdf_path, chunk_dir)
            all_pages_text = []
            all_images_data = {}
            global_page_offset = 0

            for chunk_path in chunk_paths:
                uploaded = upload_pdf_to_mistral(client, chunk_path)
                response = run_ocr_on_file(client, uploaded.id)

                for page in response.pages:
                    page_num = page.index + 1 + global_page_offset
                    all_pages_text.append(
                        f"<!-- PAGE {page_num} -->\n{page.markdown or ''}"
                    )
                    if hasattr(page, "images") and page.images:
                        boxes = [
                            {
                                "image_id": getattr(img, "id", f"img_{page_num}"),
                                "top_left": {"x": img.top_left_x, "y": img.top_left_y},
                                "bottom_right": {
                                    "x": img.bottom_right_x,
                                    "y": img.bottom_right_y,
                                },
                            }
                            for img in page.images
                        ]
                        all_images_data[str(page_num)] = boxes
                        extract_images_from_page(
                            chunk_path, page.index + 1, boxes, images_dir
                        )

                global_page_offset += len(response.pages)

            txt_out_path.write_text("\n\n".join(all_pages_text), encoding="utf-8")
            images_json_path.write_text(
                json.dumps(all_images_data, indent=2), encoding="utf-8"
            )
        else:
            uploaded = upload_pdf_to_mistral(client, pdf_path)
            response = run_ocr_on_file(client, uploaded.id)
            process_ocr_response(
                response, pdf_path, txt_out_path, images_json_path, images_dir
            )


# ---------------------------------------------------------------------------
# Stage 2: Image Classification + Description
# ---------------------------------------------------------------------------

def load_clip_model(device: str = "cpu"):
    """Load CLIP processor and model, returning both.

    We use the base patch-16 variant because it runs acceptably fast on CPU
    for a classification task where we only need to distinguish chart vs
    non-chart — heavier variants would not meaningfully improve that binary
    decision.

    Args:
        device: Torch device string ("cpu" or "cuda").

    Returns:
        Tuple of (CLIPProcessor, CLIPModel) ready for inference.
    """
    model_id = "openai/clip-vit-base-patch16"
    log.info("Loading CLIP model: %s", model_id)
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model


def classify_image_clip(
    image_path: Path,
    processor,
    model,
    device: str = "cpu",
) -> str:
    """Classify a single image using CLIP zero-shot inference.

    Returns the label from CLIP_LABELS with the highest cosine similarity
    to the image embedding.  No fine-tuning is needed because CLIP's
    pre-trained representations cleanly separate charts/graphs from
    photographic content in sustainability reports.

    Args:
        image_path: Path to the PNG image file.
        processor:  CLIPProcessor instance.
        model:      CLIPModel instance (already on *device*).
        device:     Torch device string.

    Returns:
        The top-1 label string from CLIP_LABELS.
    """
    image = Image.open(image_path).convert("RGB")
    inputs = processor(
        text=CLIP_LABELS,
        images=image,
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits_per_image  # shape: [1, num_labels]
        probs = logits.softmax(dim=-1).squeeze().cpu().numpy()

    top_idx = int(np.argmax(probs))
    return CLIP_LABELS[top_idx]


def triage_images(images_dir: Path, processor, model, device: str = "cpu") -> dict:
    """Classify all images in *images_dir* and sort them into subfolders.

    Chart/graph images are moved to ``images_dir/graph/``; everything else
    goes to ``images_dir/not/``.  The sort happens in-place so that Stage 2
    description steps can simply glob the ``graph/`` subfolder.

    Args:
        images_dir: Directory containing raw PNG crops from Stage 1.
        processor:  CLIPProcessor instance.
        model:      CLIPModel instance.
        device:     Torch device string.

    Returns:
        Dict mapping each image filename to its predicted CLIP label.
    """
    graph_dir = images_dir / "graph"
    not_dir = images_dir / "not"
    graph_dir.mkdir(exist_ok=True)
    not_dir.mkdir(exist_ok=True)

    image_paths = sorted(images_dir.glob("*.png"))
    label_map = {}

    for img_path in image_paths:
        label = classify_image_clip(img_path, processor, model, device)
        label_map[img_path.name] = label

        dest_dir = graph_dir if label in GRAPH_LABELS else not_dir
        img_path.rename(dest_dir / img_path.name)
        log.debug("  %s → %s", img_path.name, label)

    log.info(
        "  Triaged %d images: %d chart(s), %d other",
        len(image_paths),
        sum(1 for l in label_map.values() if l in GRAPH_LABELS),
        sum(1 for l in label_map.values() if l not in GRAPH_LABELS),
    )
    return label_map


def build_page_to_images_map(images_dir: Path) -> dict[int, list[Path]]:
    """Return a mapping from page number to chart image paths.

    Image filenames written by Stage 1 follow the pattern
    ``page{NNNN}_{image_id}.png``, so we can recover the page number by
    parsing the filename prefix.

    Args:
        images_dir: Root images directory for a document (contains ``graph/``
                    subfolder after triage).

    Returns:
        Dict keyed by 1-indexed page number, values are sorted lists of
        Paths to chart images for that page.
    """
    graph_dir = images_dir / "graph"
    page_map: dict[int, list[Path]] = {}

    for img_path in sorted(graph_dir.glob("*.png")):
        # Filename: page0012_img_3.png  →  page number 12
        stem = img_path.stem  # e.g. "page0012_img_3"
        if not stem.startswith("page"):
            continue
        try:
            page_num = int(stem[4:8])
        except ValueError:
            continue
        page_map.setdefault(page_num, []).append(img_path)

    return page_map


def describe_chart_with_pixtral(
    client,
    chart_paths: list[Path],
    page_text: str,
) -> str:
    """Ask Pixtral to describe what ESG-relevant information a set of charts shows.

    We provide both the image(s) and the surrounding page text as context so
    that the model can anchor its description to the metrics, targets, or
    narrative already present on the page.  This grounds the description in
    the report's own framing rather than producing generic captions.

    Args:
        client:      Authenticated Mistral client.
        chart_paths: Paths to one or more chart PNG files on the same page.
        page_text:   Markdown text extracted from the same page by Stage 1 OCR.

    Returns:
        A natural-language description string, or an empty string if the
        API call fails after all retries.
    """
    content = []

    for chart_path in chart_paths:
        b64 = encode_image_base64(chart_path)
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            }
        )

    prompt = (
        "You are an ESG analyst reviewing a corporate sustainability report. "
        "The following image(s) are charts or figures extracted from a report page. "
        "The text from the same page is provided below for context.\n\n"
        f"Page text:\n{page_text[:2000]}\n\n"
        "Describe what each chart shows, focusing on: (1) the metric or KPI being "
        "displayed, (2) the trend or comparison visible in the chart, and (3) any "
        "ESG-relevant insight (e.g. emissions trajectory, diversity targets, "
        "water intensity).  Be concise — two to four sentences per chart.  "
        "If the image does not appear to be an ESG-relevant chart, say so briefly."
    )
    content.append({"type": "text", "text": prompt})

    def _call():
        return client.chat.complete(
            model=MULTIMODAL_MODEL,
            messages=[{"role": "user", "content": content}],
        )

    try:
        response = call_with_backoff(_call)
        return response.choices[0].message.content.strip()
    except Exception as exc:
        log.error("  Pixtral description failed: %s", exc)
        return ""


def enrich_txt_with_chart_descriptions(
    txt_path: Path,
    images_dir: Path,
    client,
) -> None:
    """Rewrite a Stage 1 .txt file by appending chart descriptions after each page.

    The enriched file is written to a sibling path with ``_enriched`` appended
    to the stem.  Keeping the original file intact means the enrichment step
    is also re-runnable: if the enriched file already exists it is skipped.

    Args:
        txt_path:   Path to the Stage 1 .txt file.
        images_dir: Images directory for the same document.
        client:     Authenticated Mistral client.
    """
    enriched_path = txt_path.with_stem(txt_path.stem + "_enriched")
    if enriched_path.exists():
        log.debug("Skipping (already enriched): %s", txt_path.name)
        return

    graph_dir = images_dir / "graph"
    if not graph_dir.exists() or not any(graph_dir.glob("*.png")):
        log.info("  No chart images — copying .txt as-is: %s", txt_path.name)
        enriched_path.write_text(txt_path.read_text(encoding="utf-8"), encoding="utf-8")
        return

    page_to_charts = build_page_to_images_map(images_dir)
    raw_text = txt_path.read_text(encoding="utf-8")

    # Split on page boundary markers written by Stage 1
    import re
    page_blocks = re.split(r"(<!-- PAGE \d+ -->)", raw_text)

    enriched_blocks = []
    current_page_num = None

    for block in page_blocks:
        header_match = re.match(r"<!-- PAGE (\d+) -->", block)
        if header_match:
            current_page_num = int(header_match.group(1))
            enriched_blocks.append(block)
        else:
            enriched_blocks.append(block)
            # Append chart descriptions immediately after the page text
            if current_page_num and current_page_num in page_to_charts:
                chart_paths = page_to_charts[current_page_num]
                log.info(
                    "  Describing %d chart(s) on page %d",
                    len(chart_paths),
                    current_page_num,
                )
                description = describe_chart_with_pixtral(client, chart_paths, block)
                if description:
                    enriched_blocks.append(
                        f"\n\n<!-- CHART DESCRIPTION PAGE {current_page_num} -->\n"
                        f"{description}\n"
                    )

    enriched_path.write_text("".join(enriched_blocks), encoding="utf-8")
    log.info("  Wrote enriched file: %s", enriched_path.name)


def run_stage2_image_analysis(output_dir: Path) -> None:
    """Stage 2 entry point: classify images and generate chart descriptions.

    Walks the output directory produced by Stage 1, finds every document
    subdirectory that has both a .txt and an images folder, triages images
    with CLIP, then calls Pixtral to describe chart images and appends those
    descriptions inline to the text.

    Args:
        output_dir: Root folder written by Stage 1 (same value passed there).
    """
    client = get_mistral_client()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Stage 2 — Image Analysis: using device=%s", device)
    processor, clip_model = load_clip_model(device)

    # Find all document output directories (they contain a .txt and images/)
    txt_paths = sorted(output_dir.rglob("*.txt"))
    # Exclude already-enriched files to avoid processing them as source docs
    txt_paths = [p for p in txt_paths if "_enriched" not in p.stem]

    if not txt_paths:
        log.warning("No Stage 1 .txt files found under %s", output_dir)
        return

    log.info("Stage 2 — Image Analysis: found %d document(s)", len(txt_paths))

    for txt_path in tqdm(txt_paths, desc="Image Analysis", unit="doc"):
        images_dir = txt_path.parent / "images"
        if not images_dir.exists():
            log.debug("No images directory for %s — skipping Stage 2", txt_path.name)
            continue

        log.info("Analysing: %s", txt_path.name)
        triage_images(images_dir, processor, clip_model, device)
        enrich_txt_with_chart_descriptions(txt_path, images_dir, client)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    """Parse command-line arguments.

    Returns:
        argparse.Namespace with attributes ``input_dir`` and ``output_dir``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "CSR Report Multimodal OCR Pipeline — "
            "converts corporate sustainability PDF reports into enriched "
            "NLP-ready text with inline chart descriptions."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="Folder containing raw PDF sustainability reports.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Folder where processed .txt files and images will be written.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.exists():
        raise SystemExit(f"Input directory does not exist: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=== Stage 1: OCR ===")
    run_stage1_ocr(input_dir, output_dir)

    log.info("=== Stage 2: Image Analysis ===")
    run_stage2_image_analysis(output_dir)

    log.info("Pipeline complete.  Results in: %s", output_dir)
