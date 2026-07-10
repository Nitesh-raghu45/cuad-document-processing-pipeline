"""
LLM-Powered Clause Extraction Module (Part A).

Uses xAI Grok to identify and extract key legal clauses from contracts:
- Termination conditions
- Confidentiality clauses
- Liability clauses

Supports both zero-shot and few-shot extraction modes.
"""

from tqdm import tqdm

from src.utils import call_llm, parse_json_response, rate_limiter
from src.preprocessing import chunk_text
from prompts.clause_extraction_prompt import (
    CLAUSE_EXTRACTION_SYSTEM_PROMPT,
    get_clause_extraction_prompt,
    get_clause_extraction_prompt_few_shot,
)
import config


def extract_clauses(contract: dict, use_few_shot: bool = False) -> dict:
    """
    Extract key clauses from a single contract using the LLM.

    Handles long contracts by processing chunks and merging results.

    Args:
        contract: Dict with keys 'id', 'text', 'chunks' from preprocessing.
        use_few_shot: If True, uses few-shot prompting for improved accuracy.

    Returns:
        Dict with keys: 'termination_clause', 'confidentiality_clause',
        'liability_clause'. Values are the extracted clause texts.
    """
    chunks = contract["chunks"]

    if len(chunks) == 1:
        # Single chunk — straightforward extraction
        return _extract_from_text(chunks[0], use_few_shot)
    else:
        # Multiple chunks — extract from each and merge
        return _extract_from_chunks(chunks, use_few_shot)


def _extract_from_text(text: str, use_few_shot: bool = False) -> dict:
    """
    Extract clauses from a single text block.

    Args:
        text: Contract text to analyze.
        use_few_shot: Whether to use few-shot prompting.

    Returns:
        Dict with extracted clauses.
    """
    if use_few_shot:
        prompt = get_clause_extraction_prompt_few_shot(text)
    else:
        prompt = get_clause_extraction_prompt(text)

    rate_limiter.wait()
    response = call_llm(prompt, system_prompt=CLAUSE_EXTRACTION_SYSTEM_PROMPT)
    result = parse_json_response(response)

    # Ensure all expected keys exist
    return {
        "termination_clause": result.get("termination_clause", "Not found"),
        "confidentiality_clause": result.get("confidentiality_clause", "Not found"),
        "liability_clause": result.get("liability_clause", "Not found"),
    }


def _extract_from_chunks(chunks: list[str], use_few_shot: bool = False) -> dict:
    """
    Extract clauses from multiple chunks and merge results.

    For long contracts that exceed the LLM context window, each chunk
    is processed independently. Results are merged by selecting the
    most substantive extraction for each clause type.

    Args:
        chunks: List of text chunks from the contract.
        use_few_shot: Whether to use few-shot prompting.

    Returns:
        Dict with merged extracted clauses.
    """
    all_results = []

    for chunk in chunks:
        result = _extract_from_text(chunk, use_few_shot)
        all_results.append(result)

    # Merge: for each clause type, pick the longest non-"Not found" extraction
    merged = {}
    for clause_key in ["termination_clause", "confidentiality_clause", "liability_clause"]:
        candidates = [
            r[clause_key]
            for r in all_results
            if r[clause_key] and r[clause_key].lower() != "not found"
        ]

        if candidates:
            # If multiple chunks found the same clause type, combine them
            if len(candidates) == 1:
                merged[clause_key] = candidates[0]
            else:
                # Use the longest extraction (most complete)
                merged[clause_key] = max(candidates, key=len)
        else:
            merged[clause_key] = "Not found"

    return merged


def extract_clauses_batch(
    contracts: list[dict],
    use_few_shot: bool = False,
    show_progress: bool = True,
) -> list[dict]:
    """
    Extract clauses from a batch of contracts.

    Args:
        contracts: List of contract dicts from preprocessing.
        use_few_shot: If True, uses few-shot prompting.
        show_progress: If True, displays a progress bar.

    Returns:
        List of dicts, each containing extracted clauses and contract metadata.
    """
    results = []
    iterator = tqdm(contracts, desc="Extracting clauses", disable=not show_progress)

    for contract in iterator:
        iterator.set_postfix_str(f"{contract['id'][:30]}...")

        try:
            clauses = extract_clauses(contract, use_few_shot=use_few_shot)
            results.append({
                "contract_id": contract["id"],
                "filename": contract["filename"],
                **clauses,
            })
        except Exception as e:
            print(f"\n  ⚠ Error extracting clauses from {contract['id']}: {e}")
            results.append({
                "contract_id": contract["id"],
                "filename": contract["filename"],
                "termination_clause": f"Error: {e}",
                "confidentiality_clause": f"Error: {e}",
                "liability_clause": f"Error: {e}",
            })

    return results
