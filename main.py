"""
CUAD Document Processing Pipeline — Main Entry Point.

Orchestrates the full pipeline:
1. Download/load contract PDFs from CUAD dataset
2. Extract and preprocess text
3. Extract key clauses using LLM (xAI Grok)
4. Generate contract summaries using LLM
5. Save results to CSV and JSON
6. (Bonus) Build semantic search index over clauses

Usage:
    python main.py                    # Run full pipeline (zero-shot)
    python main.py --few-shot         # Use few-shot prompting
    python main.py --skip-download    # Skip dataset download
    python main.py --search "query"   # Run semantic search on existing results
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

import config
from src.preprocessing import load_contracts
from src.clause_extraction import extract_clauses_batch
from src.summarization import summarize_contracts_batch


def run_pipeline(
    skip_download: bool = False,
    use_few_shot: bool = False,
    enable_search: bool = True,
    num_contracts: int = None,
):
    """
    Execute the full document processing pipeline.

    Args:
        skip_download: If True, skips the dataset download step.
        use_few_shot: If True, uses few-shot prompting for clause extraction.
        enable_search: If True, builds semantic search index (bonus).
        num_contracts: Number of contracts to process (default from config).
    """
    start_time = time.time()

    print("=" * 70)
    print("  CUAD Document Processing Pipeline")
    print("  LLM: xAI Grok | Mode:", "Few-shot" if use_few_shot else "Zero-shot")
    print("=" * 70)

    # ─── Step 1: Download / Load Dataset ──────────────────────────────────
    print("\n📥 Step 1: Loading contracts...")

    if not skip_download:
        from data.download_cuad import download_cuad_dataset
        download_cuad_dataset()

    limit = num_contracts or config.NUM_CONTRACTS
    contracts = load_contracts(limit=limit)

    if not contracts:
        print("✗ No contracts loaded. Please check the data directory.")
        print(f"  Expected PDFs in: {config.CONTRACTS_DIR}")
        sys.exit(1)

    print(f"✓ Loaded {len(contracts)} contracts.")
    total_chars = sum(c["num_chars"] for c in contracts)
    total_chunks = sum(c["num_chunks"] for c in contracts)
    print(f"  Total characters: {total_chars:,}")
    print(f"  Total chunks: {total_chunks}")

    # ─── Step 2: Clause Extraction (Part A) ───────────────────────────────
    print("\n🔍 Step 2: Extracting clauses...")
    mode = "few-shot" if use_few_shot else "zero-shot"
    print(f"  Mode: {mode}")

    clause_results = extract_clauses_batch(
        contracts, use_few_shot=use_few_shot, show_progress=True
    )

    # Count successful extractions
    for clause_type in ["termination_clause", "confidentiality_clause", "liability_clause"]:
        found = sum(
            1 for r in clause_results
            if r[clause_type].lower() not in ("not found", "") and "error" not in r[clause_type].lower()
        )
        print(f"  {clause_type}: {found}/{len(clause_results)} contracts")

    # ─── Step 3: Contract Summarization (Part B) ──────────────────────────
    print("\n📝 Step 3: Generating summaries...")

    summary_results = summarize_contracts_batch(contracts, show_progress=True)

    successful_summaries = sum(
        1 for r in summary_results if "error" not in r["summary"].lower()
    )
    print(f"  Successful summaries: {successful_summaries}/{len(summary_results)}")

    # ─── Step 4: Merge Results & Save ─────────────────────────────────────
    print("\n💾 Step 4: Saving results...")

    # Merge clause and summary results
    merged_results = []
    summary_map = {r["contract_id"]: r["summary"] for r in summary_results}

    for clause_result in clause_results:
        contract_id = clause_result["contract_id"]
        merged_results.append({
            "contract_id": contract_id,
            "summary": summary_map.get(contract_id, ""),
            "termination_clause": clause_result["termination_clause"],
            "confidentiality_clause": clause_result["confidentiality_clause"],
            "liability_clause": clause_result["liability_clause"],
        })

    # Save as CSV
    df = pd.DataFrame(merged_results)
    df.to_csv(config.OUTPUT_CSV_PATH, index=False, encoding="utf-8")
    print(f"  ✓ CSV saved: {config.OUTPUT_CSV_PATH}")

    # Save as JSON
    with open(config.OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(merged_results, f, indent=2, ensure_ascii=False)
    print(f"  ✓ JSON saved: {config.OUTPUT_JSON_PATH}")

    # ─── Step 5 (Bonus): Semantic Search Index ────────────────────────────
    if enable_search:
        print("\n🔎 Step 5 (Bonus): Building semantic search index...")
        try:
            from src.embeddings import demo_semantic_search
            demo_semantic_search(clause_results)
        except ImportError as e:
            print(f"  ⚠ Skipping semantic search (missing dependency): {e}")
            print("  Install with: pip install sentence-transformers faiss-cpu")
        except Exception as e:
            print(f"  ⚠ Semantic search error: {e}")

    # ─── Done ─────────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"  ✓ Pipeline complete! ({elapsed:.1f}s)")
    print(f"  Results: {config.OUTPUT_CSV_PATH}")
    print("=" * 70)

    return merged_results


def run_search(query: str):
    """
    Run semantic search on previously extracted clauses.

    Args:
        query: Natural language search query.
    """
    from src.embeddings import SemanticSearchEngine

    engine = SemanticSearchEngine()
    engine.load()

    print(f"\n🔍 Searching for: \"{query}\"")
    print("-" * 50)

    results = engine.search(query)
    if not results:
        print("No results found. Run the pipeline first to build the index.")
        return

    for i, result in enumerate(results, 1):
        print(f"\nResult {i} (similarity: {result['similarity_score']:.3f}):")
        print(f"  Contract: {result['contract_id']}")
        print(f"  Clause Type: {result['clause_type']}")
        text = result["text"]
        if len(text) > 300:
            text = text[:300] + "..."
        print(f"  Text: {text}")


def main():
    """Parse arguments and run the pipeline."""
    parser = argparse.ArgumentParser(
        description="CUAD Document Processing Pipeline — Extract clauses and "
        "summarize legal contracts using LLMs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--few-shot",
        action="store_true",
        help="Use few-shot prompting for improved clause extraction accuracy.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip dataset download (use existing contracts in data/contracts/).",
    )
    parser.add_argument(
        "--no-search",
        action="store_true",
        help="Disable semantic search index building (bonus feature).",
    )
    parser.add_argument(
        "--num-contracts",
        type=int,
        default=None,
        help=f"Number of contracts to process (default: {config.NUM_CONTRACTS}).",
    )
    parser.add_argument(
        "--search",
        type=str,
        default=None,
        help="Run semantic search with the given query (uses existing index).",
    )

    args = parser.parse_args()

    if args.search:
        run_search(args.search)
    else:
        run_pipeline(
            skip_download=args.skip_download,
            use_few_shot=args.few_shot,
            enable_search=not args.no_search,
            num_contracts=args.num_contracts,
        )


if __name__ == "__main__":
    main()
