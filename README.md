# Langchain

A hands-on learning project for [LangChain](https://python.langchain.com/). It walks through the RAG pipeline step by step (ingestion, splitting, embeddings, vector stores) and ends with small GenAI apps that use Ollama, OpenAI and Groq.

## Project structure

```
src/langchain/
├── 1_Dataingetion/      # Loading documents (PDF, web, etc.)
├── 2_Data_tranformer/   # Text splitters: Character, Recursive, HTML, JSON
├── 3_Embeddings/        # OpenAI, HuggingFace and Ollama embeddings
├── 4_Vectorstore/       # FAISS and Chroma vector stores
├── Openai/              # Getting started with OpenAI + a simple app
├── Ollama/              # Streamlit chatbot backed by a local Llama 3.1
└── LCEL/                # LCEL chain served with FastAPI/LangServe + Streamlit client
```

| Folder | Contents |
| --- | --- |
| `1_Dataingetion` | `DataIngestion.ipynb` covers document loaders. |
| `2_Data_tranformer` | Notebooks for `CharacterTextSplitter`, `RecursiveCharacterTextSplitter`, the HTML splitter and `RecursiveJsonSplitter`. |
| `3_Embeddings` | `embendings.ipynb` (OpenAI), `huggingface.ipynb`, `ollamaemnedding.ipynb`. |
| `4_Vectorstore` | `Faiss.ipynb` and `chromadb.ipynb`, with persisted indexes in `faiss_db/` and `chroma_db/`. |
| `Openai` | `GettingStarted.ipynb` and `Simpleapp.ipynb`. |
| `Ollama` | `app.py`, a Streamlit Q&A app using `llama3.1`. |
| `LCEL` | `simplellmLCEL.ipynb`, `serve.py` (translation API) and `client.py` (Streamlit UI). |

## Requirements

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/) for dependency management
- [Ollama](https://ollama.com/) with the `llama3.1` model, for the Ollama app and the Ollama embeddings notebook
- API keys for whichever providers you use (see below)

## Setup

```bash
git clone <repo-url>
cd Langchain
uv sync            # installs the dev dependency group, including langchain, FAISS, Chroma and Streamlit
```

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=...
GROQ_API_KEY=...
HF_TOKEN=...                 # only if you use HuggingFace models that need it
LANGCHAIN_API_KEY=...        # LangSmith tracking (used by the Ollama app)
LANGCHAIN_PROJECT=...
```

Don't commit `.env`.

## Running the examples

### Notebooks

Open any `.ipynb` file in VS Code or Jupyter. Select the `.venv` kernel created by `uv sync`.

### Ollama Streamlit app

```bash
ollama pull llama3.1
uv run streamlit run src/langchain/Ollama/app.py
```

This app needs `LANGCHAIN_API_KEY` and `LANGCHAIN_PROJECT` in `.env`.

### LCEL translation server and client

Start the API server (Groq-hosted Gemma, served with LangServe at `/chain`):

```bash
uv run python src/langchain/LCEL/serve.py
```

The server listens on `http://127.0.0.1:8000`, and `/chain/playground` opens the playground. In a second terminal, start the Streamlit client:

```bash
uv run streamlit run src/langchain/LCEL/client.py
```

`serve.py` imports `langserve` and `fastapi`. These aren't in `pyproject.toml` yet, so install them first:

```bash
uv add --dev "langserve[all]" fastapi uvicorn
```

## Tech stack

LangChain, LangChain Core and Community, LCEL, OpenAI, Ollama, Groq, HuggingFace (sentence-transformers), FAISS, ChromaDB, Streamlit, FastAPI and LangServe.

## Notes

- The sample data (`attention.pdf`, `speech.txt`, `records.xml`) is for the loader and splitter examples.
- The `faiss_db/` and `chroma_db/` folders hold vector indexes built by the notebooks. You can regenerate them by re-running those notebooks.
