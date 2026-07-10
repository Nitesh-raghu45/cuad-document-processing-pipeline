"""
PDF Text Extraction and Preprocessing Module.

Handles extracting text from contract PDFs, normalizing the text,
and chunking long documents for LLM processing.
"""

import re
from pathlib import Path

import fitz  # PyMuPDF

import config


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """
    Extract all text content from a PDF file.

    Uses PyMuPDF (fitz) for reliable text extraction from legal documents,
    handling multi-column layouts and embedded fonts.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Extracted text as a single string.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        RuntimeError: If text extraction fails.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    try:
        doc = fitz.open(str(pdf_path))
        pages_text = []

        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            if text.strip():
                pages_text.append(text)

        doc.close()

        full_text = "\n\n".join(pages_text)

        if not full_text.strip():
            raise RuntimeError(
                f"No text extracted from {pdf_path.name}. "
                "The PDF may be image-based (scanned)."
            )

        return full_text

    except fitz.FileDataError as e:
        raise RuntimeError(f"Failed to read PDF {pdf_path.name}: {e}")


def normalize_text(text: str) -> str:
    """
    Clean and normalize extracted contract text.

    Performs the following normalization steps:
    1. Fix encoding artifacts and special characters
    2. Normalize whitespace (collapse multiple spaces/newlines)
    3. Remove page headers/footers and page numbers
    4. Fix common OCR/extraction artifacts
    5. Standardize quotes and dashes

    Args:
        text: Raw extracted text from PDF.

    Returns:
        Cleaned and normalized text.
    """
    if not text:
        return ""

    # Replace common Unicode artifacts
    replacements = {
        "\u2018": "'",   # Left single quote
        "\u2019": "'",   # Right single quote
        "\u201c": '"',   # Left double quote
        "\u201d": '"',   # Right double quote
        "\u2013": "-",   # En dash
        "\u2014": "--",  # Em dash
        "\u2026": "...", # Ellipsis
        "\u00a0": " ",   # Non-breaking space
        "\u00ad": "",    # Soft hyphen
        "\uf0b7": "- ",  # Bullet point
        "\u25aa": "- ",  # Black small square (bullet)
        "\ufeff": "",    # BOM
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # Remove page numbers (standalone numbers on a line)
    text = re.sub(r"\n\s*\d{1,3}\s*\n", "\n", text)

    # Remove common headers/footers patterns
    text = re.sub(
        r"(?i)(page\s+\d+\s*(of\s+\d+)?|confidential|privileged\s+and\s+confidential)",
        "",
        text,
    )

    # Collapse multiple blank lines into at most two
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse multiple spaces into one
    text = re.sub(r"[ \t]{2,}", " ", text)

    # Fix hyphenated line breaks (word-\nbreak → wordbreak)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    # Strip leading/trailing whitespace from each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Final strip
    text = text.strip()

    return text


def chunk_text(text: str, max_chars: int = None, overlap: int = None) -> list[str]:
    """
    Split long text into overlapping chunks suitable for LLM context windows.

    Splits at paragraph boundaries when possible to preserve context.
    Each chunk overlaps with the next to avoid losing information at boundaries.

    Args:
        text: The full contract text.
        max_chars: Maximum characters per chunk (default from config).
        overlap: Number of overlapping characters between chunks (default from config).

    Returns:
        List of text chunks.
    """
    if max_chars is None:
        max_chars = config.MAX_CHUNK_CHARS
    if overlap is None:
        overlap = config.CHUNK_OVERLAP_CHARS

    # If text fits in a single chunk, return as-is
    if len(text) <= max_chars:
        return [text]

    chunks = []
    paragraphs = text.split("\n\n")
    current_chunk = ""

    for paragraph in paragraphs:
        # If adding this paragraph would exceed the limit
        if len(current_chunk) + len(paragraph) + 2 > max_chars:
            if current_chunk:
                chunks.append(current_chunk.strip())

                # Start new chunk with overlap from the end of previous chunk
                if overlap > 0 and len(current_chunk) > overlap:
                    current_chunk = current_chunk[-overlap:] + "\n\n" + paragraph
                else:
                    current_chunk = paragraph
            else:
                # Single paragraph exceeds max_chars — force split by sentences
                sentences = re.split(r"(?<=[.!?])\s+", paragraph)
                sub_chunk = ""
                for sentence in sentences:
                    if len(sub_chunk) + len(sentence) + 1 > max_chars:
                        if sub_chunk:
                            chunks.append(sub_chunk.strip())
                        sub_chunk = sentence
                    else:
                        sub_chunk += " " + sentence if sub_chunk else sentence
                current_chunk = sub_chunk
        else:
            current_chunk += "\n\n" + paragraph if current_chunk else paragraph

    # Don't forget the last chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def get_contract_id(pdf_path: str | Path) -> str:
    """
    Generate a clean contract ID from the PDF filename.

    Args:
        pdf_path: Path to the contract PDF.

    Returns:
        A sanitized contract identifier string.
    """
    name = Path(pdf_path).stem
    # Clean up the name: remove special chars, limit length
    clean = re.sub(r"[^\w\s-]", "", name)
    clean = re.sub(r"\s+", "_", clean.strip())
    return clean[:80]  # Limit length


def load_contracts(contracts_dir: Path = None, limit: int = None) -> list[dict]:
    """
    Load and preprocess all contracts from the contracts directory.

    Args:
        contracts_dir: Directory containing contract PDFs.
        limit: Maximum number of contracts to load.

    Returns:
        List of dicts with keys: 'id', 'path', 'raw_text', 'text', 'chunks'.
    """
    if contracts_dir is None:
        contracts_dir = config.CONTRACTS_DIR
    if limit is None:
        limit = config.NUM_CONTRACTS

    pdf_files = sorted(contracts_dir.glob("*.pdf"))[:limit]

    if not pdf_files:
        print(f"No PDF files found in {contracts_dir}")
        return []

    contracts = []
    for pdf_path in pdf_files:
        try:
            raw_text = extract_text_from_pdf(pdf_path)
            clean_text = normalize_text(raw_text)
            chunks = chunk_text(clean_text)

            contracts.append({
                "id": get_contract_id(pdf_path),
                "path": str(pdf_path),
                "filename": pdf_path.name,
                "raw_text": raw_text,
                "text": clean_text,
                "chunks": chunks,
                "num_chars": len(clean_text),
                "num_chunks": len(chunks),
            })
        except Exception as e:
            print(f"  ⚠ Skipping {pdf_path.name}: {e}")

    return contracts
