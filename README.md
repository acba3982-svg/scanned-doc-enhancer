# scanned-doc-enhancer

扫描 PDF 或图片高清修复命令行工具：增强黑色印刷字、红色公章与骑缝章，保护蓝笔签字，不做 OCR 重排。

A CLI tool for scanned PDFs and images. It sharpens printed black text and red seals, preserves blue ink, and never rewrites text with OCR.

## Install / 安装

~~~bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
~~~

On macOS/Linux use .venv/bin/python. Requires Python 3.10+.

## Examples / 示例

~~~bash
python scripts/enhance_doc.py "scan.pdf" --ref-page 2 --pages 1,3,5 --preview
python scripts/enhance_doc.py "photo.png" -o "photo_enhanced.png" --preview
python scripts/enhance_doc.py "scans_folder" -o "enhanced_folder" --dpi 300 --max-mb 15
~~~

Defaults: output suffix _高清版; PDF 300 DPI; red gamma 0.67, gain 1.22; JPEG 4:4:4 quality 92 with fallback down to 82 for the PDF size target. JPG images use quality 95 and 4:4:4. PNG output is lossless. PDF pages outside --pages, including --ref-page, are copied without re-rendering.

Run python scripts/enhance_doc.py --help for all options. Always review the optional 200% preview for fine stamp codes, overlapping black print, and handwritten signatures. A scan cannot reveal source information that was never captured.
