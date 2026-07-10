# CUAD Document Processing Pipeline with LLMs

A production-quality Python pipeline that uses Large Language Models (Groq + Llama 3.3 70B) to analyze legal contracts from the [CUAD dataset](https://www.atticusprojectai.org/cuad), extract specific clauses, and summarize key terms.

## Features

- **PDF Text Extraction**: Robust extraction from legal contract PDFs using PyMuPDF
- **Text Preprocessing**: Normalization, cleaning, and intelligent chunking for LLM processing
- **Clause Extraction**: LLM-powered identification of termination, confidentiality, and liability clauses
- **Contract Summarization**: Concise 100-150 word summaries highlighting purpose, obligations, and risks
- **Semantic Search** *(Bonus)*: Embedding-based search across all extracted clauses using FAISS
- **Few-Shot Prompting** *(Bonus)*: Hand-crafted examples to improve extraction accuracy

## Architecture

```mermaid
flowchart TD
    A[CUAD Dataset<br/>510 Legal Contracts] --> B[Download & Select<br/>50 Contract PDFs]
    B --> C[PDF Text Extraction<br/>PyMuPDF]
    C --> D[Text Preprocessing<br/>Normalize, Clean, Chunk]
    D --> E{Contract Chunks}
    
    E --> F[Clause Extraction<br/>Part A]
    E --> G[Contract Summarization<br/>Part B]
    
    F --> |Groq API| F1[Termination Clauses]
    F --> |Groq API| F2[Confidentiality Clauses]
    F --> |Groq API| F3[Liability Clauses]
    
    G --> |Groq API| G1[100-150 Word Summary]
    
    F1 & F2 & F3 & G1 --> H[Merge Results]
    
    H --> I[CSV Output]
    H --> J[JSON Output]
    H --> K[Semantic Search Index<br/>FAISS + Embeddings]
    
    style A fill:#1a1a2e,color:#e0e0e0
    style F fill:#16213e,color:#e0e0e0
    style G fill:#16213e,color:#e0e0e0
    style I fill:#0f3460,color:#e0e0e0
    style J fill:#0f3460,color:#e0e0e0
    style K fill:#533483,color:#e0e0e0
```

## Pipeline Flow

1. **Data Loading**: Downloads CUAD dataset from GitHub, selects 50 contract PDFs
2. **Preprocessing**: Extracts text via PyMuPDF, normalizes encoding/whitespace, chunks long contracts
3. **Clause Extraction (Part A)**: Sends each contract to Groq (Llama 3.3 70B) with engineered prompts to extract:
   - Termination conditions
   - Confidentiality clauses  
   - Liability clauses
4. **Summarization (Part B)**: Generates 100-150 word summaries covering purpose, obligations, and risks
5. **Output**: Saves results to CSV and JSON with schema `[contract_id, summary, termination_clause, confidentiality_clause, liability_clause]`
6. **Bonus — Semantic Search**: Builds FAISS index from clause embeddings for natural language queries

## Setup & Installation

### Prerequisites

- Python 3.10+
- Groq API key ([get one free here](https://console.groq.com/keys))

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd <repository-name>

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

```bash
# Copy the environment template
cp .env.example .env

# Edit .env and add your API key
# GROQ_API_KEY=your_groq_api_key_here
```

## Usage

### Run Full Pipeline

```bash
# Standard run (zero-shot prompting, 50 contracts)
python main.py

# With few-shot prompting for improved accuracy
python main.py --few-shot

# Process a smaller subset for testing
python main.py --num-contracts 5

# Skip dataset download (use existing contracts)
python main.py --skip-download

# Disable semantic search (faster execution)
python main.py --no-search
```

### Semantic Search (Bonus)

After running the pipeline, search across all extracted clauses:

```bash
# Search for specific legal concepts
python main.py --search "What happens if a party breaches the agreement?"
python main.py --search "How is confidential information protected?"
python main.py --search "limitations on liability and damages"
```

### Run Tests

```bash
python -m pytest tests/ -v
```

## Output Format

Results are saved in both CSV and JSON format in the `output/` directory.

### CSV Schema

| Column | Description |
|--------|-------------|
| `contract_id` | Unique identifier derived from the PDF filename |
| `summary` | 100-150 word summary of the contract |
| `termination_clause` | Extracted termination conditions text |
| `confidentiality_clause` | Extracted confidentiality obligations text |
| `liability_clause` | Extracted liability/indemnification text |

### JSON Example

```json
{
  "contract_id": "EMPLOYMENTAGREEMENT_Example",
  "summary": "This employment agreement establishes a working relationship between...",
  "termination_clause": "Either party may terminate this Agreement upon thirty (30) days...",
  "confidentiality_clause": "Employee agrees to hold in confidence all proprietary...",
  "liability_clause": "The Company shall not be liable for any indirect damages..."
}
```

## Project Structure

```
├── main.py                          # Pipeline entry point & CLI
├── config.py                        # Configuration constants
├── requirements.txt                 # Dependencies
├── .env.example                     # API key template
├── data/
│   ├── download_cuad.py             # Dataset download script
│   └── contracts/                   # Contract PDFs (gitignored)
├── src/
│   ├── preprocessing.py             # PDF extraction & text normalization
│   ├── clause_extraction.py         # LLM clause extraction (Part A)
│   ├── summarization.py             # LLM summarization (Part B)
│   ├── embeddings.py                # Semantic search (Bonus)
│   └── utils.py                     # Groq client, retry logic, JSON parsing
├── prompts/
│   ├── clause_extraction_prompt.py  # Clause extraction prompts
│   ├── summarization_prompt.py      # Summarization prompts
│   └── few_shot_examples.py         # Few-shot examples (Bonus)
├── output/
│   ├── results.csv                  # Extraction results
│   └── results.json                 # Extraction results (JSON)
└── tests/
    └── test_pipeline.py             # Unit tests
```

## Approach

### Prompt Engineering

- **Zero-shot**: Detailed system prompts that define the extraction task, expected output format (JSON), and guidelines for handling missing clauses
- **Few-shot** *(Bonus)*: Hand-crafted examples from real contract patterns demonstrating correct extraction behavior, including edge cases like missing clauses

### Handling Long Contracts

Contracts that exceed the LLM context window are split into overlapping chunks:
1. Text is split at paragraph boundaries to preserve context
2. Each chunk has configurable overlap (default 500 chars) to avoid losing clause boundaries
3. Results from multiple chunks are merged by selecting the most substantive extraction

### Rate Limiting & Reliability

- Exponential backoff retry logic (via `tenacity`) for API resilience
- Configurable rate limiting to respect API quotas
- Graceful error handling with per-contract error reporting

### Semantic Search (Bonus)

- Uses `sentence-transformers` (all-MiniLM-L6-v2) to generate embeddings for all extracted clauses
- Builds a FAISS index for efficient cosine similarity search
- Enables natural language queries across the entire clause corpus

## Evaluation Considerations

| Criterion | Implementation |
|-----------|---------------|
| **Accuracy** | Carefully engineered prompts with structured JSON output; few-shot mode for improved precision |
| **Code Quality** | Modular design, comprehensive docstrings, type hints, consistent style |
| **LLM Utilization** | Efficient chunking, low temperature for consistency, retry logic, rate limiting |
| **Reproducibility** | Requirements pinned, `.env.example` provided, clear setup instructions |
| **Creativity** | Semantic search, few-shot experiments, progress tracking, comprehensive CLI |

## License

This project was created as a take-home assignment for an AI internship position.
