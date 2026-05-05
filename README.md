# Agentic RAG System

> A production-grade Retrieval-Augmented Generation system built with CrewAI — searches PDF documents semantically and falls back to web search when needed.

---

## Overview

This system combines local LLM inference, vector search, and multi-agent orchestration to answer questions grounded in your documents. When the PDF doesn't contain a sufficient answer, it automatically falls back to a live web search.

---

## Prerequisites

| Requirement | Version / Notes |
|---|---|
| Python | 3.11+ |
| RAM | 8 GB minimum |
| Ollama | With `deepseek-r1` model pulled |
| FireCrawl API Key | Free tier available at [firecrawl.dev](https://www.firecrawl.dev/) |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/abhishekmnnit6022/agentic-rag.git
cd agentic-rag

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Open .env and set your FIRECRAWL_API_KEY

# 5. Pull and start the Ollama model (separate terminal)
ollama pull deepseek-r1
ollama serve

# 6. Launch the application
streamlit run app_deep_seek.py
```

Application runs at **http://localhost:8501**

---

## How It Works

```
User uploads PDF  →  Asks a question
                          ↓
               Vector search over PDF
                          ↓
              Answer found?  ──No──→  Web search via FireCrawl
                   ↓                           ↓
              Synthesized response ←───────────┘
```

---

## Tech Stack

| Component | Purpose |
|---|---|
| [CrewAI](https://www.crewai.com/) | Multi-agent orchestration |
| [Qdrant](https://qdrant.tech/) | Vector database |
| [FastEmbed](https://github.com/qdrant/fastembed) | Document embeddings |
| [FireCrawl](https://www.firecrawl.dev/) | Web search fallback |
| [Streamlit](https://streamlit.io/) | User interface |
| [Ollama](https://ollama.com/) | Local LLM inference |

---

## Project Structure

```
agentic-rag/
├── src/agentic_rag/
│   └── tools/
│       └── custom_tool.py     # RAG + web search tools
├── app_deep_seek.py           # Main Streamlit application
├── requirements.txt
├── .env.example
└── README.md
```

---

## Configuration
### Changing the LLM Model

In `app_deep_seek.py`:

```python
llm = LLM(
    model="ollama/deepseek-r1:7b",   # Replace with preferred model
    base_url="http://localhost:11434"
)
```

Other supported models: `deepseek-r1:1.5b`, `llama2:7b`, `neural-chat:7b`

### Adjusting Chunk Size

In `src/agentic_rag/tools/custom_tool.py`:

```python
chunker = SemanticChunker(
    threshold=0.5,     # Semantic similarity threshold
    chunk_size=512,    # Characters per chunk
    min_sentences=1
)
```

> Reduce `chunk_size` to `256` if you encounter memory issues.

---

## Limitations

- Single-user only (session-based, no multi-tenancy)
- PDF input only — DOCX, images, and scanned files are not supported
- Requires a locally running Ollama server
- No persistent conversation history across sessions
- Subject to FireCrawl API rate limits on the free tier

---

## Troubleshooting




**Ollama not responding**
```bash
curl http://localhost:11434   # Should return a response
ollama serve                  # Start if not running
```

**FireCrawl API key error**
```bash
cat .env | grep FIRECRAWL_API_KEY
```
Obtain a free key at [firecrawl.dev](https://www.firecrawl.dev/).

**PDF indexing fails** — verify the file is not corrupted, check read permissions, and try a different PDF.

---

## License

[MIT License](LICENSE)

---

## Contact

- **GitHub:** [@abhishekmnnit6022](https://github.com/abhishekmnnit6022)
- **Email:** abhishekrastogi151@gmail.com