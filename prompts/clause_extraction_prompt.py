"""
Prompt Templates for Clause Extraction.

Contains carefully engineered prompts for extracting specific legal clauses
from contract text using LLMs. Supports both zero-shot and few-shot modes.
"""


CLAUSE_EXTRACTION_SYSTEM_PROMPT = """You are an expert legal analyst specializing in contract review and clause extraction. Your task is to carefully analyze legal contract text and extract specific clauses with high precision.

Guidelines:
- Extract ONLY the relevant text that pertains to each clause type.
- If a clause type is not present in the contract, return "Not found" for that clause.
- Preserve the original wording of the contract as much as possible.
- If multiple instances of a clause type exist, include all of them separated by " | ".
- Be thorough but concise — include the essential clause text without unnecessary surrounding context.
- Focus on substantive clauses, not just section headings."""


def get_clause_extraction_prompt(contract_text: str) -> str:
    """
    Build the zero-shot clause extraction prompt.

    Args:
        contract_text: The preprocessed contract text (or chunk).

    Returns:
        Complete prompt string for the LLM.
    """
    return f"""{CLAUSE_EXTRACTION_SYSTEM_PROMPT}

Analyze the following legal contract text and extract these specific clauses:

1. **Termination Clause**: Conditions under which the agreement can be terminated, including notice periods, termination for cause, termination for convenience, and any consequences of termination.

2. **Confidentiality Clause**: Obligations regarding confidential information, including what constitutes confidential information, duration of confidentiality obligations, permitted disclosures, and exceptions.

3. **Liability Clause**: Limitations on liability, indemnification obligations, disclaimers of warranties, caps on damages, and allocation of risk between parties.

CONTRACT TEXT:
---
{contract_text}
---

Respond in the following JSON format ONLY (no additional text):
{{
    "termination_clause": "The exact text of the termination clause(s) found in the contract, or 'Not found' if absent.",
    "confidentiality_clause": "The exact text of the confidentiality clause(s) found in the contract, or 'Not found' if absent.",
    "liability_clause": "The exact text of the liability clause(s) found in the contract, or 'Not found' if absent."
}}"""


def get_clause_extraction_prompt_few_shot(contract_text: str) -> str:
    """
    Build the few-shot clause extraction prompt with examples.

    Uses carefully selected examples to guide the LLM's extraction behavior.
    Few-shot prompting typically improves extraction accuracy and consistency.

    Args:
        contract_text: The preprocessed contract text (or chunk).

    Returns:
        Complete prompt string with few-shot examples.
    """
    from prompts.few_shot_examples import CLAUSE_EXTRACTION_EXAMPLES

    examples_text = ""
    for i, example in enumerate(CLAUSE_EXTRACTION_EXAMPLES, 1):
        examples_text += f"""
--- EXAMPLE {i} ---
CONTRACT EXCERPT:
{example['input']}

EXTRACTED CLAUSES:
{example['output']}
"""

    return f"""{CLAUSE_EXTRACTION_SYSTEM_PROMPT}

Here are examples of correct clause extraction:
{examples_text}
--- END OF EXAMPLES ---

Now, analyze the following contract and extract the same types of clauses:

CONTRACT TEXT:
---
{contract_text}
---

Respond in the following JSON format ONLY (no additional text):
{{
    "termination_clause": "The exact text of the termination clause(s) found in the contract, or 'Not found' if absent.",
    "confidentiality_clause": "The exact text of the confidentiality clause(s) found in the contract, or 'Not found' if absent.",
    "liability_clause": "The exact text of the liability clause(s) found in the contract, or 'Not found' if absent."
}}"""
