# NovaTech Self-Improving Enterprise Knowledge Agent

I built this project to explore what happens when a RAG application cannot find enough information to answer a question.

Most knowledge assistants answer questions using the documents available to them. But in an enterprise, policies may be incomplete, outdated or even contradictory. I wanted to build an assistant that not only handles these situations but also keeps track of what is missing, so the knowledge base can be improved based on employee queries.

The project uses fictional HR and company policy documents for NovaTech Solutions.

**Current status:** The employee-facing agent and knowledge gap tracking are working. I am currently developing the administrator resolution workflow.

## Key features

- Answers employee questions using retrieved policy documents, with source references and eligibility conditions.
- Rewrites follow-up questions using recent conversation history.
- Uses LangGraph to route queries based on the available evidence (`sufficient`, `partial`, `insufficient`, `conflicting` or `out_of_scope`).
- Retrieves four document chunks initially and retries once with eight chunks if the evidence is incomplete.
- Combines evidence evaluation and answer generation in one structured LLM call per retrieval attempt to reduce unnecessary API calls.
- Identifies outdated policy information and unresolved contradictions.
- Stores knowledge gaps in SQLite and groups similar questions using exact matching and embedding similarity.
- Manages conversational sessions using unique thread IDs, in-memory checkpoints and idle-session cleanup.
- Uses LangSmith to trace queries, retrieval, routing and knowledge gap logging.

## Employee agent workflow

The graph first decides whether a question needs rewriting based on conversation history. After retrieval, the LLM generates an answer and assesses the evidence. The router then selects one of four paths.

The four conditional routes in `check_evidence()` are:

| Route | When it is selected | Next step |
|---|---|---|
| `sufficient_or_out_of_scope` | Evidence is sufficient or the question is outside policy scope | Return the answer or refusal |
| `partial_or_insufficient` | Evidence is incomplete and no retry has been made | Expand retrieval to 8 chunks and evaluate again |
| `conflicting` | Applicable policies contradict each other without a supported resolution | Log the conflict, then return the response |
| `retry_exhausted` | Evidence is still partial or insufficient after one retry | Log the knowledge gap, then return the response |

Only partial or insufficient evidence triggers a retry. An unresolved conflict is logged directly.

## How knowledge gaps are managed

For example, if an employee asks whether interns can work remotely from another country, the assistant may find the remote work policy without finding any rules about interns or working abroad.

Instead of assuming that the policy applies to interns, the agent expands retrieval once. If the information is still missing, it explains the limitation to the employee and logs the gap.

I also wanted to avoid creating a separate database entry every time somebody asks the same question in a slightly different way.

The database logic first checks for an exact match. If none is found, it compares the new gap's embedding with existing gap embeddings using cosine similarity. Matching records have their occurrence count and last reported timestamp updated; unmatched gaps are inserted as new records.

Each record includes the question, evidence status, reason, occurrence count, review status and timestamps. This makes it possible for an administrator to identify recurring questions that the current policy documents do not cover.

## Tech stack

- **Python, LangChain and LangGraph** — application logic and agent workflow
- **Groq (`openai/gpt-oss-120b`)** — LLM
- **Gemini (`gemini-embedding-001`) and ChromaDB** — embeddings and retrieval
- **SQLite and NumPy** — gap storage and cosine similarity
- **Pydantic** — structured output validation
- **PyPDF** — document loading
- **LangSmith** — tracing and debugging
- **Rich** — terminal output

## Project structure

NovaTech_Knowledge_Agent/
├── config.py
├── schemas.py
├── models.py
├── knowledge_base.py
├── prompts.py
├── nodes.py
├── workflow.py
├── session_manager.py
├── database.py
├── main.py
├── data/
│   └── policies/
├── requirements.txt
└── .env

## Setup

Run the following commands from the project folder in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a .env file in the project root and add your own API keys.

```dotenv
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key

# Optional: LangSmith tracing
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=novatech-knowledge-agent
```

Enable tracing if you have configured LangSmith. Set `LANGSMITH_ENDPOINT` if your workspace requires a specific endpoint.

Place the synthetic policy PDFs in `data/policies/` and run:

```powershell
python main.py
```

The application creates the vector store when the collection is empty and reuses it on subsequent runs. Enter `exit` to end the conversation.

### Example questions

- How many days of annual leave are regular full-time employees entitled to?
- Does it include interns?
- Can interns work remotely from another country?
- Am I entitled to 18 or 24 days of annual leave?
- What is the hotel reimbursement limit for standard business trips to Bengaluru?

## Work in progress

The next part of the project is an administrator resolution agent. The idea is for an administrator to upload an approved policy against a pending knowledge gap, after which the agent will validate the document, determine whether it can be added or used to replace an existing policy, and re-evaluate the original question before marking the gap as resolved.

Other planned improvements:

- FastAPI backend and Streamlit employee/admin interfaces.
- LLM evaluation and additional guardrails.
- Docker deployment.

The current implementation runs through a CLI. Conversation history is stored in memory and is lost when the application stops, while knowledge gaps persist in SQLite. Document updates and the administrator resolution loop are not fully automated yet.
