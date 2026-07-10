"""
Prompt Templates for Contract Summarization.

Contains prompts for generating concise, structured summaries of legal contracts
highlighting the purpose, obligations, and risks.
"""


SUMMARIZATION_SYSTEM_PROMPT = """You are an expert legal analyst. Your task is to generate concise, accurate summaries of legal contracts that highlight the most important aspects for business stakeholders."""


def get_summarization_prompt(contract_text: str) -> str:
    """
    Build the contract summarization prompt.

    Args:
        contract_text: The preprocessed contract text (or chunk).

    Returns:
        Complete prompt string for the LLM.
    """
    return f"""{SUMMARIZATION_SYSTEM_PROMPT}

Generate a concise summary (100-150 words) of the following legal contract. The summary must cover:

1. **Purpose of the Agreement**: What is this contract about? What is the business relationship?
2. **Key Obligations**: What are the main responsibilities of each party?
3. **Notable Risks or Penalties**: What are the significant risks, penalties, or consequences outlined?

Important guidelines:
- Stay within 100-150 words.
- Use clear, professional language accessible to non-lawyers.
- Focus on the most material terms and conditions.
- Do not include boilerplate or trivial details.

CONTRACT TEXT:
---
{contract_text}
---

Respond with ONLY the summary text (no headers, no JSON, no formatting markers). Write it as a single coherent paragraph."""


def get_summarization_prompt_for_chunks(summaries: list[str]) -> str:
    """
    Build a prompt to merge multiple chunk summaries into one final summary.

    When a contract is too long and must be processed in chunks, each chunk
    gets its own summary. This prompt merges them into a single coherent summary.

    Args:
        summaries: List of summary strings from individual chunks.

    Returns:
        Prompt to merge summaries.
    """
    summaries_text = "\n\n".join(
        f"Chunk {i + 1} Summary:\n{s}" for i, s in enumerate(summaries)
    )

    return f"""{SUMMARIZATION_SYSTEM_PROMPT}

The following are partial summaries of different sections of the same legal contract. Merge them into a single coherent summary (100-150 words) covering:

1. Purpose of the Agreement
2. Key Obligations of each party
3. Notable Risks or Penalties

PARTIAL SUMMARIES:
---
{summaries_text}
---

Respond with ONLY the merged summary text (100-150 words, single paragraph, no formatting markers)."""
