"""
CUAD Dataset Downloader.

Downloads a subset of contracts from the CUAD (Contract Understanding Atticus Dataset)
GitHub repository and organizes them for processing.
"""

import os
import sys
import zipfile
import shutil
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import config


def download_cuad_dataset():
    """
    Download the CUAD dataset from GitHub.

    The CUAD dataset is hosted on GitHub at:
    https://github.com/TheAtticusProject/cuad

    This function downloads the repository ZIP, extracts the contract PDFs,
    and selects a subset of contracts as specified in config.NUM_CONTRACTS.

    Returns:
        list[Path]: List of paths to the downloaded contract PDF files.
    """
    import urllib.request

    zip_path = config.DATA_DIR / "cuad.zip"
    extract_dir = config.DATA_DIR / "raw"

    # Check if contracts are already downloaded
    existing_pdfs = list(config.CONTRACTS_DIR.glob("*.pdf"))
    if len(existing_pdfs) >= config.NUM_CONTRACTS:
        print(f"✓ Found {len(existing_pdfs)} contracts already downloaded.")
        return sorted(existing_pdfs)[: config.NUM_CONTRACTS]

    # Download the dataset ZIP
    print(f"Downloading CUAD dataset from GitHub...")
    print(f"  URL: {config.CUAD_DATASET_URL}")

    extract_dir.mkdir(parents=True, exist_ok=True)

    try:
        urllib.request.urlretrieve(
            config.CUAD_DATASET_URL,
            zip_path,
            reporthook=_download_progress,
        )
        print("\n✓ Download complete.")
    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        print("\nPlease manually download the CUAD dataset:")
        print(f"  1. Go to: https://github.com/TheAtticusProject/cuad")
        print(f"  2. Click 'Code' → 'Download ZIP'")
        print(f"  3. Extract the ZIP and copy PDF files to: {config.CONTRACTS_DIR}")
        return []

    # Extract ZIP
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_dir)
    print("✓ Extraction complete.")

    # Find and copy PDF files
    pdf_files = list(extract_dir.rglob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files in dataset.")

    # Select subset
    selected_pdfs = sorted(pdf_files)[: config.NUM_CONTRACTS]

    # Copy to contracts directory
    for pdf in selected_pdfs:
        dest = config.CONTRACTS_DIR / pdf.name
        if not dest.exists():
            shutil.copy2(pdf, dest)

    # Cleanup
    if zip_path.exists():
        os.remove(zip_path)

    final_pdfs = sorted(config.CONTRACTS_DIR.glob("*.pdf"))[: config.NUM_CONTRACTS]
    print(f"✓ {len(final_pdfs)} contracts ready for processing.")

    return final_pdfs


def _download_progress(block_num, block_size, total_size):
    """Display download progress."""
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(100, downloaded * 100 / total_size)
        bar_len = 40
        filled = int(bar_len * percent / 100)
        bar = "█" * filled + "░" * (bar_len - filled)
        sys.stdout.write(f"\r  [{bar}] {percent:.1f}%")
        sys.stdout.flush()


def list_available_contracts():
    """
    List all contracts currently available in the contracts directory.

    Returns:
        list[Path]: Sorted list of contract PDF paths.
    """
    pdfs = sorted(config.CONTRACTS_DIR.glob("*.pdf"))
    if not pdfs:
        print("No contracts found. Run download_cuad_dataset() first.")
    else:
        print(f"Available contracts ({len(pdfs)}):")
        for i, pdf in enumerate(pdfs, 1):
            size_kb = pdf.stat().st_size / 1024
            print(f"  {i:3d}. {pdf.name} ({size_kb:.0f} KB)")
    return pdfs


if __name__ == "__main__":
    download_cuad_dataset()
