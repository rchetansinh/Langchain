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
uv sync            # installs all dependencies from pyproject.toml / uv.lock
```

## Environment variables (`.env`)

Create a `.env` file in the project root. It is loaded with `python-dotenv` (`load_dotenv()`) and is listed in `.gitignore`, so it is never committed. Use one `KEY=value` per line, with no spaces around `=` and no quotes.

```env
OPENAI_API_KEY=sk-...
GROQ_API_KEY=gsk_...
HF_TOKEN=hf_...
LANGCHAIN_API_KEY=lsv2_...
LANGCHAIN_PROJECT=my-project-name
```

| Variable | Required for | Where to get it |
| --- | --- | --- |
| `OPENAI_API_KEY` | OpenAI chat models and embeddings (`langchain-openai`): `Openai/` notebooks, `3_Embeddings/embendings.ipynb` | [platform.openai.com/api-keys](https://platform.openai.com/api-keys) |
| `GROQ_API_KEY` | Groq-hosted Gemma in `LCEL/serve.py` and `LCEL/simplellmLCEL.ipynb` | [console.groq.com/keys](https://console.groq.com/keys) |
| `HF_TOKEN` | Downloading HuggingFace models/embeddings (`3_Embeddings/huggingface.ipynb`). Optional for public models, but avoids rate limits | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |
| `LANGCHAIN_API_KEY` | LangSmith tracing (used by `Ollama/app.py`) | [smith.langchain.com](https://smith.langchain.com/) |
| `LANGCHAIN_PROJECT` | Name of the LangSmith project that traces are grouped under | You choose it |

The Ollama app also sets `LANGCHAIN_TRACING_V2=true` in code. Ollama itself needs no key, because it runs locally.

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

## Libraries used and why

All of these are declared in `pyproject.toml` (the `dev` group, plus two runtime dependencies) and installed by `uv sync`.

### LangChain core

| Library | Why it is used |
| --- | --- |
| `langchain` | The main framework: chains, prompts, and the LCEL pipe (`\|`) composition syntax. |
| `langchain-classic` | Legacy APIs that moved out of `langchain` 1.x, such as `create_retrieval_chain` and `create_stuff_documents_chain` for RAG chains. |
| `langchain-community` | Community integrations: document loaders (PDF, web, Wikipedia, arXiv), the FAISS vector store and chat message history. |
| `langchain-text-splitters` | Splitting documents into chunks: Character, Recursive, HTML and JSON splitters (`2_Data_tranformer/`). |

### Model providers

| Library | Why it is used |
| --- | --- |
| `langchain-openai` | OpenAI chat models and `OpenAIEmbeddings` (`Openai/`, `3_Embeddings/`). Needs `OPENAI_API_KEY`. |
| `langchain-groq` | Groq-hosted models (Gemma) for the fast LCEL translation API. Needs `GROQ_API_KEY`. |
| `langchain-ollama` | Local models (`llama3.1`) and Ollama embeddings, with no API key. Used by `Ollama/app.py`. |
| `langchain-huggingface` | HuggingFace embeddings wrapper (`HuggingFaceEmbeddings`). |
| `huggingface-hub` | Downloads models from the HuggingFace Hub. Uses `HF_TOKEN`. |
| `sentence-transformers` | Runs open-source embedding models locally (for example `all-MiniLM-L6-v2`). |

### Vector stores

| Library | Why it is used |
| --- | --- |
| `faiss-cpu` | FAISS similarity search, an in-memory index saved to `faiss_db/`. |
| `chromadb` | Chroma, a persistent vector database saved to `chroma_db/`. |
| `langchain-chroma` | The LangChain wrapper around Chroma (`Chroma` vector store). |

### Document loading

| Library | Why it is used |
| --- | --- |
| `pypdf` | PDF loading with `PyPDFLoader`. |
| `pymupdf` | Faster PDF loading with `PyMuPDFLoader`. |
| `bs4` (BeautifulSoup) | HTML parsing for `WebBaseLoader` and the HTML splitter. |
| `arxiv` | Loads research papers from arXiv (`ArxivLoader`). Pinned to `1.4.8`. |
| `wikipedia` | Loads Wikipedia pages (`WikipediaLoader`). |

### Serving and UI

| Library | Why it is used |
| --- | --- |
| `langserve` | Exposes a LangChain chain as a REST API with a playground (`LCEL/serve.py`). |
| `fastapi` | The web framework that LangServe runs on. |
| `uvicorn` | The ASGI server that runs the FastAPI app. |
| `sse-starlette` | Server-sent events, which LangServe needs for streaming responses. |
| `streamlit` | Web UIs: the Ollama chatbot and the LCEL client. |

### Tooling

| Library | Why it is used |
| --- | --- |
| `dotenv` (`python-dotenv`) | Loads API keys from `.env` into the environment. |
| `ipykernel` | Lets VS Code and Jupyter run the notebooks in the `.venv`. |

`src/langchain/LCEL/requirements.txt` is an older, broader list (it also has `duckdb`, `pandas`, `SQLAlchemy`, `unstructured`, `youtube_transcript_api` and others) kept for the LCEL notebook experiments. It isn't needed for the apps above.

## Notes

- The sample data (`attention.pdf`, `speech.txt`, `records.xml`) is for the loader and splitter examples.
- The `faiss_db/` and `chroma_db/` folders hold vector indexes built by the notebooks. You can regenerate them by re-running those notebooks.
