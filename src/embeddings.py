"""
Semantic Search over Extracted Clauses (Bonus Feature).

Uses sentence-transformers for embedding generation and FAISS for
efficient similarity search across all extracted clauses from the
contract corpus.
"""

import json
import pickle
from pathlib import Path

import numpy as np

import config


class SemanticSearchEngine:
    """
    Embedding-based semantic search engine for legal clauses.

    Indexes all extracted clauses from processed contracts and enables
    natural language queries to find relevant clauses across the corpus.
    """

    def __init__(self):
        """Initialize the search engine (lazy-loads models)."""
        self._model = None
        self._index = None
        self._documents = []  # List of (contract_id, clause_type, clause_text)

    @property
    def model(self):
        """Lazy-load the sentence transformer model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            print(f"Loading embedding model: {config.EMBEDDING_MODEL}...")
            self._model = SentenceTransformer(config.EMBEDDING_MODEL)
            print("✓ Embedding model loaded.")
        return self._model

    def build_index(self, extraction_results: list[dict]):
        """
        Build a FAISS index from extracted clauses.

        Args:
            extraction_results: List of dicts with 'contract_id' and clause keys.
        """
        import faiss

        self._documents = []
        texts = []

        clause_types = [
            "termination_clause",
            "confidentiality_clause",
            "liability_clause",
        ]

        for result in extraction_results:
            contract_id = result["contract_id"]
            for clause_type in clause_types:
                clause_text = result.get(clause_type, "")
                if clause_text and clause_text.lower() not in ("not found", ""):
                    self._documents.append((contract_id, clause_type, clause_text))
                    texts.append(clause_text)

        if not texts:
            print("No clauses to index.")
            return

        print(f"Generating embeddings for {len(texts)} clauses...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        embeddings = np.array(embeddings, dtype="float32")

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        # Build FAISS index
        self._index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
        self._index.add(embeddings)

        print(f"✓ FAISS index built with {self._index.ntotal} vectors.")

    def search(self, query: str, top_k: int = None) -> list[dict]:
        """
        Search for clauses semantically similar to the query.

        Args:
            query: Natural language search query.
            top_k: Number of results to return.

        Returns:
            List of dicts with 'contract_id', 'clause_type', 'text', 'score'.
        """
        import faiss

        if self._index is None or self._index.ntotal == 0:
            print("Index is empty. Run build_index() first.")
            return []

        if top_k is None:
            top_k = config.SEMANTIC_SEARCH_TOP_K

        # Encode query
        query_embedding = self.model.encode([query])
        query_embedding = np.array(query_embedding, dtype="float32")
        faiss.normalize_L2(query_embedding)

        # Search
        scores, indices = self._index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self._documents):
                contract_id, clause_type, text = self._documents[idx]
                results.append({
                    "contract_id": contract_id,
                    "clause_type": clause_type,
                    "text": text,
                    "similarity_score": float(score),
                })

        return results

    def save(self, directory: Path = None):
        """
        Save the index and documents to disk.

        Args:
            directory: Directory to save files to.
        """
        import faiss

        if directory is None:
            directory = config.EMBEDDINGS_DIR

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        if self._index is not None:
            faiss.write_index(self._index, str(directory / "clause_index.faiss"))

        with open(directory / "documents.pkl", "wb") as f:
            pickle.dump(self._documents, f)

        print(f"✓ Search index saved to {directory}")

    def load(self, directory: Path = None):
        """
        Load a previously saved index from disk.

        Args:
            directory: Directory to load files from.
        """
        import faiss

        if directory is None:
            directory = config.EMBEDDINGS_DIR

        directory = Path(directory)
        index_path = directory / "clause_index.faiss"
        docs_path = directory / "documents.pkl"

        if index_path.exists() and docs_path.exists():
            self._index = faiss.read_index(str(index_path))
            with open(docs_path, "rb") as f:
                self._documents = pickle.load(f)
            print(
                f"✓ Loaded index with {self._index.ntotal} vectors "
                f"and {len(self._documents)} documents."
            )
        else:
            print("No saved index found. Run build_index() first.")


def demo_semantic_search(extraction_results: list[dict]):
    """
    Run a demonstration of the semantic search capability.

    Shows example queries and their results.

    Args:
        extraction_results: List of dicts with extracted clauses.
    """
    engine = SemanticSearchEngine()
    engine.build_index(extraction_results)
    engine.save()

    demo_queries = [
        "What happens if a party breaches the agreement?",
        "How is confidential information protected?",
        "What are the limitations on damages?",
        "Can either party terminate without cause?",
        "What are the indemnification obligations?",
    ]

    print("\n" + "=" * 70)
    print("SEMANTIC SEARCH DEMO")
    print("=" * 70)

    for query in demo_queries:
        print(f"\n🔍 Query: \"{query}\"")
        print("-" * 50)

        results = engine.search(query, top_k=3)
        for i, result in enumerate(results, 1):
            print(f"\n  Result {i} (score: {result['similarity_score']:.3f}):")
            print(f"  Contract: {result['contract_id']}")
            print(f"  Type: {result['clause_type']}")
            # Show truncated text
            text = result["text"]
            if len(text) > 200:
                text = text[:200] + "..."
            print(f"  Text: {text}")

    return engine
