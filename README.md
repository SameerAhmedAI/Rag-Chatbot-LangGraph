# 🚀 Engineering Knowledge Base Assistant - RAG Chatbot with LangGraph

A document-grounded conversational AI chatbot for an internal engineering team's knowledge base, built with **Retrieval-Augmented Generation (RAG)**, **LangChain**, and **ChromaDB**, and extended with a **LangGraph multi-agent workflow**. It answers questions strictly from ingested project plans, incident postmortems, budget records, and API guidelines (PDF, DOCX, TXT, Excel) rather than the LLM's general training knowledge, and supports multi-turn follow-ups and cross-document reasoning.

---

## 🏗️ System Architecture & Workflow

The project is built in two tiers that share one retrieval backend:

1. **Intermediate (`/chat`):** A conversational RAG pipeline: document ingestion, local embedding, vector indexing, retrieval, prompt engineering, and multi-turn QA via LangChain.
2. **Advanced (`/agent-chat`):** The same retrieval backend routed through a LangGraph `StateGraph` with conditional routing and a self-critique/refinement step.

The demo corpus is a fictional engineering organization ("Falcon Horizon") whose documents reference each other: an incident postmortem cites a risk flagged in the project plan, and a budget sheet reflects tooling changes made after that incident. This makes cross-document reasoning testable.

### 🔄 Upload and Chat Pipeline (Workflow)

```mermaid
graph TD
    Upload([Document Upload]) --> Factory[LoaderFactory]
    Factory -->|by file extension| Loaders[PDF / DOCX / TXT / Excel Loader]
    Loaders --> Chunk[RecursiveCharacterTextSplitter]
    Chunk --> Embed[all-MiniLM-L6-v2 Embeddings]
    Embed --> Chroma[(ChromaDB)]

    Question([User Question]) --> Mode{Endpoint}
    Mode -->|/chat| Rewrite[QueryRewriter]
    Mode -->|/agent-chat| Agent[LangGraph Agent]
    Rewrite --> Retrieve[Retriever: top-k similarity search]
    Retrieve --> Chroma
    Chroma --> Context[Context + Source Citations]
    Context --> LLM[Groq LLM]
    LLM --> Memory[SessionMemory Update]
    Memory --> Answer([Grounded Answer])
    Agent --> LLM
```

### 🤖 LangGraph Agent (State Diagram)

```mermaid
graph TD
    Start([Question + Recent History]) --> Router{router}
    Router -->|rag| RetrieveNode[retrieve]
    Router -->|general| GenerateGeneral[generate - general reply]
    RetrieveNode --> GenerateRag[generate - grounded draft]
    GenerateRag --> Critique[critique]
    Critique -->|unsupported claims| Rewrite[Rewrite Answer]
    Critique -->|supported| Final([Final Answer])
    Rewrite --> Final
    GenerateGeneral --> Final
```

| Node | Responsibility |
| :--- | :--- |
| **router** | Classifies the question as `rag` (needs documents) or `general`, using the last two conversation turns so short follow-ups route correctly |
| **retrieve** | Pulls top-k chunks from ChromaDB using a history-resolved rewrite of the question (RAG path only) |
| **generate** | Produces a draft grounded in retrieved context, or a plain conversational reply on the general path |
| **critique** | Checks the draft against retrieved context and rewrites it if it finds unsupported claims (RAG path only) |

### 🧩 Design Patterns

- **Ingestion (Strategy):** A `DocumentLoader` abstract base class with four concrete loaders, selected at runtime by `LoaderFactory`. Adding a format means writing one class and registering it.
- **Vector Storage (Repository):** `VectorStoreRepository` wraps all ChromaDB persistence, chunking, and querying.
- **Services:** `Retriever`, `QAChain`, `QueryRewriter`, and `SessionMemory` are classes with defined interfaces. `SessionMemory` replaced a module-level mutable dict that was unsafe under concurrent requests.
- **Agent Nodes (Strategy):** Each LangGraph node implements a shared `AgentNode` interface, so each is independently testable.

### ⚙️ Retrieval Configuration

| Setting | Detail |
| :--- | :--- |
| **Chunking** | 1000 characters, 150 overlap, split on paragraph, then sentence, then word boundaries |
| **Embeddings** | `all-MiniLM-L6-v2`, run locally on CPU (no external embedding API) |
| **Retrieval** | Top-k similarity search, `k=8` (raised from 4 to improve compound-question coverage) |
| **Query Rewriting** | Resolves pronouns and implicit references using session history before retrieval |
| **Memory** | Per-`session_id` history, capped at the 12 most recent messages (6 turns) |

---

## 🛠️ Technology Stack

### Backend
- **API:** FastAPI
- **LLM:** Groq (`openai/gpt-oss-120b`)
- **Orchestration:** LangChain, LangGraph
- **Vector Database:** ChromaDB (persisted to disk, survives restarts)
- **Embeddings:** sentence-transformers (`all-MiniLM-L6-v2`)
- **Document Parsing:** pypdf, python-docx, openpyxl / pandas
- **Testing:** pytest

---

## 📂 Project Directory Structure

```
Rag-Chatbot-LangGraph/
├── backend/
│   ├── chains/
│   │   └── query_rewriter.py     # QueryRewriter: resolves follow-ups before retrieval
│   ├── config.py                 # pydantic-settings configuration (reads backend/.env)
│   └── .env                      # Environment variables (must live inside backend/)
├── docs/
│   ├── architecture_file.mmd     # End-to-end system architecture (Mermaid)
│   ├── workflow_diagram.mmd      # Upload and chat sequence diagram (Mermaid)
│   ├── langgraph_state_diagram.mmd # LangGraph agent state machine (Mermaid)
│   ├── demonstration.md          # Walkthrough with real request/response evidence
│   └── research_manual.md        # Comparison of naive RAG vs Graph RAG
└── README.md
```

---

## 🚀 Installation & Local Setup

### Prerequisites
- **Python 3**
- **Groq API Key** for LLM access (embeddings run locally on CPU, so no embedding API key is needed)

### Step 1: Clone the Repository
```bash
git clone https://github.com/SameerAhmedAI/Rag-Chatbot-LangGraph.git
cd Rag-Chatbot-LangGraph
```

### Step 2: Configure the Backend Environment
The `.env` file must be created **inside `backend/`**, because `config.py` resolves it relative to the directory `uvicorn` is run from.

```bash
cd backend
```

---

## 📡 API Endpoint Reference

### Chat
| HTTP Method | Endpoint | Access Level | Description |
| :--- | :--- | :--- | :--- |
| **POST** | `/chat` | Public | Conversational RAG via the LangChain QA chain (Intermediate) |
| **POST** | `/agent-chat` | Public | LangGraph agent with routing and self-critique (Advanced) |

---


## 👤 Author

**Sameer Ahmed** — BSAI student at SZABIST Karachi (2023–2027).

- **GitHub:** [SameerAhmedAI](https://github.com/SameerAhmedAI)
- **LinkedIn:** [sameer-ahmed-ai](https://linkedin.com/in/sameer-ahmed-ai)
- **Portfolio:** [sameerahmed.me](https://sameerahmed.me)
- **Email:** [sameerahmedrahi@gmail.com](mailto:sameerahmedrahi@gmail.com)

---
