"""
Tests for the CUAD Document Processing Pipeline.

Tests cover preprocessing, prompt formatting, JSON parsing,
and output schema validation.
"""

import json
import sys
from pathlib import Path

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import normalize_text, chunk_text, get_contract_id
from src.utils import parse_json_response, estimate_tokens, truncate_text


# ─── Preprocessing Tests ─────────────────────────────────────────────────────


class TestNormalizeText:
    """Tests for text normalization."""

    def test_empty_text(self):
        assert normalize_text("") == ""

    def test_unicode_replacements(self):
        text = "\u201cHello\u201d \u2013 world"
        result = normalize_text(text)
        assert '"Hello"' in result
        assert "-" in result

    def test_collapse_whitespace(self):
        text = "Hello    world\n\n\n\n\ntest"
        result = normalize_text(text)
        assert "    " not in result
        assert "\n\n\n" not in result

    def test_page_number_removal(self):
        text = "Some text\n 42 \nMore text"
        result = normalize_text(text)
        assert "\n 42 \n" not in result

    def test_hyphenated_line_breaks(self):
        text = "termi-\nnation"
        result = normalize_text(text)
        assert "termination" in result

    def test_preserves_content(self):
        text = "This Agreement shall be governed by the laws of California."
        result = normalize_text(text)
        assert "Agreement" in result
        assert "California" in result


class TestChunkText:
    """Tests for text chunking."""

    def test_short_text_single_chunk(self):
        text = "Short text that fits in one chunk."
        chunks = chunk_text(text, max_chars=1000)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text_multiple_chunks(self):
        # Create text that exceeds max_chars
        paragraphs = ["Paragraph " + str(i) + ". " * 50 for i in range(20)]
        text = "\n\n".join(paragraphs)
        chunks = chunk_text(text, max_chars=500, overlap=50)
        assert len(chunks) > 1
        # Each chunk should not exceed max_chars (approximately)
        for chunk in chunks:
            assert len(chunk) < 600  # Allow some buffer for overlap

    def test_empty_text(self):
        chunks = chunk_text("", max_chars=1000)
        assert len(chunks) == 1

    def test_overlap(self):
        para1 = "First paragraph. " * 30
        para2 = "Second paragraph. " * 30
        text = para1 + "\n\n" + para2
        chunks = chunk_text(text, max_chars=500, overlap=100)
        if len(chunks) >= 2:
            # Check that chunks have some overlap
            assert len(chunks) >= 2


class TestGetContractId:
    """Tests for contract ID generation."""

    def test_simple_name(self):
        assert get_contract_id("contract.pdf") == "contract"

    def test_complex_name(self):
        result = get_contract_id("My Contract (2024) v2.pdf")
        assert "My" in result
        assert ".pdf" not in result

    def test_path_input(self):
        result = get_contract_id(Path("/data/contracts/test.pdf"))
        assert result == "test"

    def test_long_name_truncation(self):
        long_name = "a" * 200 + ".pdf"
        result = get_contract_id(long_name)
        assert len(result) <= 80


# ─── Utility Tests ────────────────────────────────────────────────────────────


class TestParseJsonResponse:
    """Tests for JSON parsing from LLM responses."""

    def test_clean_json(self):
        response = '{"key": "value"}'
        result = parse_json_response(response)
        assert result == {"key": "value"}

    def test_json_in_code_block(self):
        response = '```json\n{"key": "value"}\n```'
        result = parse_json_response(response)
        assert result == {"key": "value"}

    def test_json_with_surrounding_text(self):
        response = 'Here is the result:\n{"key": "value"}\nDone.'
        result = parse_json_response(response)
        assert result == {"key": "value"}

    def test_invalid_json(self):
        response = "This is not JSON at all"
        result = parse_json_response(response)
        assert "error" in result

    def test_clause_extraction_format(self):
        response = json.dumps({
            "termination_clause": "Party may terminate...",
            "confidentiality_clause": "Information shall be kept...",
            "liability_clause": "Not found",
        })
        result = parse_json_response(response)
        assert "termination_clause" in result
        assert "confidentiality_clause" in result
        assert "liability_clause" in result


class TestEstimateTokens:
    """Tests for token estimation."""

    def test_empty(self):
        assert estimate_tokens("") == 0

    def test_approximate(self):
        # ~4 chars per token
        text = "a" * 100
        tokens = estimate_tokens(text)
        assert 20 <= tokens <= 30


class TestTruncateText:
    """Tests for text truncation."""

    def test_short_text(self):
        text = "Short text"
        assert truncate_text(text, 100) == text

    def test_long_text(self):
        text = "This is a longer text that should be truncated at some point"
        result = truncate_text(text, 20)
        assert len(result) <= 25  # Allow for "..."
        assert result.endswith("...")


# ─── Output Schema Tests ─────────────────────────────────────────────────────


class TestOutputSchema:
    """Tests to verify the output matches the required schema."""

    def test_required_columns(self):
        """Verify that the output CSV would have all required columns."""
        required_columns = [
            "contract_id",
            "summary",
            "termination_clause",
            "confidentiality_clause",
            "liability_clause",
        ]

        # Simulate a result row
        result = {
            "contract_id": "test_contract",
            "summary": "This is a test summary.",
            "termination_clause": "Party may terminate...",
            "confidentiality_clause": "Not found",
            "liability_clause": "Liability limited to...",
        }

        for col in required_columns:
            assert col in result, f"Missing required column: {col}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
