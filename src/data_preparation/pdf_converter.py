import argparse
import hashlib
import json
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    RapidOcrOptions, OcrMode,
)


"""
Converts the given pdf to docling document markdown
"""

def convert_pdf(pdf_path: Path, output_root: Path) -> Path:
    """
    converts the given pdf to markdown and saves it uses RapidOCR for scanned documents
    :param pdf_path: input pdf
    :param output_root: where to save the results
    :return: the saved path
    """
    print(f"Converting {pdf_path} to {output_root}")
    pdf_path = pdf_path.expanduser().resolve()

    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected an existing PDF: {pdf_path}")

    # A content hash identifies this exact version of the PDF.
    hasher = hashlib.sha256()
    with pdf_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    document_id = hasher.hexdigest()

    options = PdfPipelineOptions()
    options.do_ocr = True
    options.do_table_structure = True
    options.ocr_options = RapidOcrOptions(mode=OcrMode.FULL_PAGE)

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options)
        }
    )

    print(f"Converting: {pdf_path.name}")
    result = converter.convert(pdf_path)

    # Do not silently accept a partially converted document.
    if result.status != ConversionStatus.SUCCESS:
        raise RuntimeError(
            f"Conversion was incomplete: {result.status}\n"
            f"Details: {result.errors}"
        )

    document = result.document
    markdown = document.export_to_markdown()

    if not markdown.strip():
        raise RuntimeError("Conversion produced empty Markdown.")

    output_dir = output_root / f"{pdf_path.stem}_{document_id[:12]}"
    output_dir.mkdir(parents=True, exist_ok=False)

    (output_dir / "document.md").write_text(
        markdown, encoding="utf-8"
    )
    document.save_as_json(output_dir / "document.json")

    metadata = {
        "document_id": document_id,
        "source_filename": pdf_path.name,
        "source_path": str(pdf_path),
        "page_count": len(document.pages),
        "table_count": len(document.tables),
        "picture_count": len(document.pictures),
        "markdown_characters": len(markdown),
        "parser": "docling",
        "ocr_enabled": True,
        "table_structure_enabled": True,
    }

    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(metadata, indent=2))
    print(f"\nSaved to: {output_dir.resolve()}")
    return output_dir


if __name__ == "__main__":
    """
        id single-pdf argument is available then scan and convert given document else 
        scan and convert all the input document at one go
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--single-pdf",
        action="store_true",
        help="Convert a single PDF",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        help="Path to the input PDF",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("parsed_documents"),
        help="Output folder",
    )

    args = parser.parse_args()

    if args.single_pdf:
        if args.pdf is None:
            parser.error("--pdf is required when using --single-pdf")
        convert_pdf(args.pdf, args.output)
    else:
        from pathlib import Path
        from config.base_config import get_config
        cfg = get_config()
        ROOT = cfg.root_dir
        folder = ROOT/"Data/Pfizer_sample_20"

        for pdf in folder.rglob("*"):
            if pdf.is_file() and pdf.suffix.lower() == ".pdf" and pdf.name != "023-FDA-Appendix-in-Support-1.pdf":
                try:
                    convert_pdf(pdf,Path("Data/parsed_documents"))
                except Exception as exc:
                    print(f"Failed: {pdf}: {exc}")