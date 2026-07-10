"""
LLM-Powered Contract Summarization Module (Part B).

Uses xAI Grok to generate concise 100-150 word summaries of legal contracts,
highlighting:
- Purpose of the agreement
- Key obligations of each party
- Notable risks or penalties
"""

from tqdm import tqdm

from src.utils import call_llm, rate_limiter
from prompts.summarization_prompt import (
    SUMMARIZATION_SYSTEM_PROMPT,
    get_summarization_prompt,
    get_summarization_prompt_for_chunks,
)
import config


def summarize_contract(contract: dict) -> str:
    """
    Generate a concise summary of a single contract using the LLM.

    For long contracts processed in chunks, generates partial summaries
    first, then merges them into a single coherent summary.

    Args:
        contract: Dict with keys 'id', 'text', 'chunks' from preprocessing.

    Returns:
        Summary string (100-150 words).
    """
    chunks = contract["chunks"]

    if len(chunks) == 1:
        # Single chunk — direct summarization
        return _summarize_text(chunks[0])
    else:
        # Multiple chunks — summarize each, then merge
        return _summarize_chunks(chunks)


def _summarize_text(text: str) -> str:
    """
    Summarize a single text block.

    Args:
        text: Contract text to summarize.

    Returns:
        Summary string.
    """
    prompt = get_summarization_prompt(text)

    rate_limiter.wait()
    response = call_llm(prompt, system_prompt=SUMMARIZATION_SYSTEM_PROMPT)

    # Clean up the response (remove any markdown artifacts)
    summary = response.strip()
    summary = summary.strip('"').strip("'")

    return summary


def _summarize_chunks(chunks: list[str]) -> str:
    """
    Summarize multiple chunks and merge into one coherent summary.

    Strategy:
    1. Generate a summary for each chunk
    2. Merge all chunk summaries into a final 100-150 word summary

    Args:
        chunks: List of text chunks from the contract.

    Returns:
        Merged summary string.
    """
    # Step 1: Summarize each chunk
    chunk_summaries = []
    for chunk in chunks:
        summary = _summarize_text(chunk)
        chunk_summaries.append(summary)

    # Step 2: Merge chunk summaries into final summary
    merge_prompt = get_summarization_prompt_for_chunks(chunk_summaries)

    rate_limiter.wait()
    final_summary = call_llm(merge_prompt, system_prompt=SUMMARIZATION_SYSTEM_PROMPT)

    return final_summary.strip().strip('"').strip("'")


def summarize_contracts_batch(
    contracts: list[dict],
    show_progress: bool = True,
) -> list[dict]:
    """
    Summarize a batch of contracts.

    Args:
        contracts: List of contract dicts from preprocessing.
        show_progress: If True, displays a progress bar.

    Returns:
        List of dicts with 'contract_id' and 'summary' keys.
    """
    results = []
    iterator = tqdm(contracts, desc="Summarizing contracts", disable=not show_progress)

    for contract in iterator:
        iterator.set_postfix_str(f"{contract['id'][:30]}...")

        try:
            summary = summarize_contract(contract)
            results.append({
                "contract_id": contract["id"],
                "summary": summary,
            })
        except Exception as e:
            print(f"\n  ⚠ Error summarizing {contract['id']}: {e}")
            results.append({
                "contract_id": contract["id"],
                "summary": f"Error: {e}",
            })

    return results
