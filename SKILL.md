---
name: scanned-doc-enhancer
description: Enhance scanned PDFs and raster documents while preserving original text layout, red seals, blue signatures, and unselected PDF pages. Use this skill for requests to sharpen black print, strengthen pale red stamps or seam seals, clean gray paper backgrounds, compare scans, or compress enhanced PDF output. 适用于扫描 PDF、PNG、JPG、TIFF 的黑字清晰化、公章和骑缝章提色、签字保护、背景去灰、指定页修复及体积控制；用户提到“扫描件高清修复”“红章发淡”“压章文字变灰”时使用。
---

# Scanned document enhancer

Use scripts/enhance_doc.py from this skill directory. The tool works on image-based pages; it does not recognize, rewrite, or reflow text.

## Setup

Install dependencies in a virtual environment:

~~~bash
python -m pip install -r requirements.txt
~~~

## Workflow

1. Inspect the input type, page count, orientation, and available output space. Keep the original file unchanged.
2. For PDFs, use --ref-page N only when an actual clear printed-text page exists. That 1-based page is copied without image recompression and supplies the black-core and stroke-width target. If there is no suitable page, omit it.
3. Run the CLI. For critical documents, enable --preview and inspect stamp/black-text overlaps and handwriting at 200% before delivery.
4. Report output path, file size, processed pages, reference-page result, and any visible limitations. Do not claim invisible source strokes were recovered.

## CLI

~~~bash
python scripts/enhance_doc.py INPUT [-o OUTPUT] [--pages all|1,3,5] [--ref-page 2] [--dpi 300] [--stamp-gamma 0.67] [--stamp-gain 1.22] [--max-mb 15] [--preview]
~~~

- INPUT: one PDF, PNG, JPG, JPEG, TIFF, or a folder containing these file types. Batch mode reads only files directly in the folder.
- -o/--output: output file; for batch input, output folder. Default appends _高清版. TIFF and PNG images default to PNG; JPEG defaults to JPEG.
- --pages: 1-based PDF page list or all (default). Unselected pages are copied.
- --ref-page: 1-based PDF reference page. This page is always copied, even if included in --pages. Omit for single images or when no clear benchmark exists.
- --dpi: PDF output raster resolution, 150–600, default 300. Processing normalizes to 400 DPI and reconstructs at about 600 DPI.
- --stamp-gamma, --stamp-gain: red optical-density boost, defaults 0.67 and 1.22. Lower gamma raises pale red more.
- --max-mb: PDF file-size limit, default 15 decimal MB. The CLI tries JPEG quality 92, 90, 88, 85, 82 with 4:4:4 sampling and raises an error if it cannot reach the target at quality 82. It never silently switches to 4:2:0.
- --preview: create an automatic 200% original/enhanced crop near colored ink or dense text.

## Processing and cautions

The script estimates local paper color, separates optical densities for black, red, and blue, reconstructs black print with Richardson–Lucy deconvolution and Sauvola soft thresholding, adjusts median stroke width, sharpens and boosts red stamps nonlinearly, protects spectrally blue pen and large handwriting-like black strokes, then recombines layers. It uses no OCR and does not synthesize missing glyphs.

Automatic handwriting identification is conservative and may miss small black signatures or classify unusually large printed marks. Check these regions visually. Pale source details hidden completely by ink cannot be reconstructed. The file-size limit may be impossible for long or complex PDFs, especially when unselected pages are already large. For non-scanned/vector PDFs, processed pages become raster images; retain the original as the editable source. For multi-frame TIFF, the current CLI processes the first frame only.
