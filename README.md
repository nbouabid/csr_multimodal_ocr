# CSR Multimodal OCR Pipeline

Converts raw corporate sustainability report PDFs into NLP-ready text documents enriched with AI-generated descriptions of charts, graphs, and figures — capturing ESG data that is invisible to text-only processing.

---

## Business or policy problem

Corporate sustainability reports routinely disclose their most important quantitative data — emissions trajectories, water intensity trends, diversity statistics, energy reduction targets — in the form of charts, bar graphs, and tables rather than prose sentences. Standard text extraction pipelines discard these entirely, meaning that any downstream NLP measure of disclosure quality, specificity, or action orientation is built on an incomplete picture of what companies actually reported.

For a Big 4 ESG advisory team comparing disclosure quality across hundreds of reports, or a regulator assessing the informativeness of climate-related financial disclosures under TCFD or SEC rules, this gap is not a technical inconvenience — it is a systematic blind spot that biases measurement toward firms that happen to write in prose rather than visualize in charts.

This pipeline addresses that gap by combining Mistral's OCR model (which produces structured page-level markdown with image bounding boxes) with CLIP zero-shot classification (which triages chart images from decorative photographs) and Mistral's Pixtral multimodal model (which generates natural-language descriptions of ESG-relevant charts grounded in the surrounding page text). The output is a per-document `.txt` file in which chart descriptions are inserted inline at the point where each chart appeared in the original report, making the full informational content of the document available to any text-based NLP pipeline.

---

## Methodology

The pipeline runs in two sequential stages:

**Stage 1 — OCR and image extraction**

Each PDF in the input directory is uploaded to the Mistral Files API and processed with `mistral-ocr-latest`. The model returns page-level markdown text and the bounding boxes of all detected images in normalized [0, 1] coordinates. Pages are written to a per-document `.txt` file with `<!-- PAGE N -->` markers preserving page boundaries. Image regions are rasterized at 200 DPI using pdf2image (poppler) and saved as PNG crops alongside the text.

For PDFs that exceed 200 MB or 1,000 pages, the pipeline automatically splits them into 200-page chunks before uploading, then merges the results. This keeps individual API requests within upload limits without requiring manual intervention.

**Stage 2 — Image classification and chart description**

All PNG crops for a document are classified with CLIP (`openai/clip-vit-base-patch16`) using zero-shot inference across 12 labels spanning chart types (bar chart, pie chart, line graph, scatter plot, table, infographic, diagram) and non-ESG content (photograph, logo, landscape). Images whose top-1 prediction falls in the chart/graph subset are moved to a `graph/` subfolder; all others are discarded for this stage.

Chart images are then grouped by page number and sent to `pixtral-12b-latest` together with the markdown text from the same page. The prompt instructs Pixtral to focus on (1) the metric being displayed, (2) the trend or comparison visible, and (3) any ESG-relevant insight. The resulting description is inserted inline into the per-document `.txt` file immediately after the page text, within a `<!-- CHART DESCRIPTION PAGE N -->` comment block.

Both stages are resumable: documents with an existing `.txt` output (Stage 1) or `_enriched.txt` output (Stage 2) are skipped, so the pipeline can be interrupted and restarted without re-billing for already-processed files.

All API calls use exponential backoff retry (up to 5 attempts, base delay 2 seconds) to handle transient rate-limit and server errors common during large batch runs.

---

## Data

- **Input:** Corporate sustainability report PDFs. Expected naming convention: `EXCHANGE_TICKER_YEAR.pdf` (e.g., `NYSE_AAPL_2022.pdf`), though the pipeline processes any PDF in the input directory regardless of filename.
- **Output per document:** A `<stem>/` subdirectory containing `<stem>.txt` (Stage 1 OCR text with page markers), `images.json` (per-page bounding box metadata), `images/graph/<filename>.png` (chart crops), `images/not/<filename>.png` (non-chart crops), and `<stem>_enriched.txt` (Stage 2 text with chart descriptions inserted).
- **Limitations:** Pixtral descriptions are grounded in the page text and image content but are not verified against external data sources. Chart quality (axis labels, data values) affects description quality. Very small images (<100×100 px) may be misclassified by CLIP.

---

## Key outputs

- Per-document enriched `.txt` files with chart descriptions inserted inline at the page level.
- `images.json` files recording bounding boxes for all detected images, useful for downstream spatial analysis.
- Structured image library (`graph/` vs. `not/`) that can be used independently for visual analysis or BERTopic multimodal topic modeling.

---

## Skills demonstrated

Mistral AI OCR API, Pixtral multimodal model, CLIP zero-shot image classification (HuggingFace Transformers), pdf2image / poppler rasterization, PyPDF2 PDF splitting, exponential backoff retry, resumable batch processing, pathlib, argparse

---

## How to run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

You also need poppler installed on your system for pdf2image:
- macOS: `brew install poppler`
- Ubuntu/Debian: `sudo apt-get install poppler-utils`

**2. Set your Mistral API key**
```bash
export MISTRAL_API_KEY=your_key_here
```

**3. Run the pipeline**
```bash
python main.py --input-dir /path/to/csr_pdfs --output-dir /path/to/output
```

The pipeline processes all `.pdf` files found recursively under `--input-dir`. Stage 1 (OCR) runs first across all documents, then Stage 2 (image classification + description) runs across all Stage 1 outputs. Progress bars track both stages.

**4. Check outputs**
Each processed document produces a subdirectory under `--output-dir`. The `_enriched.txt` file is the primary output for downstream NLP analysis.
# csr_multimodal_ocr
