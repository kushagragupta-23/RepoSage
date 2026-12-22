# Mapping to Sir's In-Class Labs 1-6

RepoSage deliberately keeps the course pattern visible.

| Sir's lab | RepoSage implementation |
|---|---|
| Lab 1 - LLM Generation Parameters | `temperature=0.1` for factual codebase answers |
| Lab 2 - Introduction to LangChain | `init_chat_model`, runnable model, `ChatPromptTemplate` |
| Lab 3 - Structured Output Generation | Pydantic `RepoSageResponse` + `with_structured_output` |
| Lab 4 - RAG | local documents -> `RecursiveCharacterTextSplitter(1000, 200)` -> `OllamaEmbeddings` -> Chroma -> similarity + BM25/EnsembleRetriever |
| Lab 5 - Advanced RAG | MMR and optional `MultiQueryRetriever` |
| Lab 6 - RAG with LangGraph | `State(TypedDict)` and `START -> retrieve -> generate -> check_sources -> END` |

## Project-specific additions only

1. A local repository loader instead of `WebBaseLoader`/PDF loaders.
2. Python AST parsing so functions/classes become retrievable evidence units.
3. Secret-file and build-directory exclusions.
4. File/symbol/line metadata in answers.
5. CLI, Streamlit and FastAPI wrappers around the same RAG logic.
6. A BM25 tokenizer that splits identifiers such as `validate_bearer_header` into words.
7. A `check_sources` graph node that flags sources the model named but never received.
8. A small built-in embedding model and optional Groq answers, so the app also runs without Ollama.
9. Notebook cells as documents, and scores for both the search and the written answers.
10. Rules in `ranking.py` that order the merged BM25 and Chroma results. They replace the fixed 0.7/0.3 weights of `EnsembleRetriever`, which the notebook still shows.
11. An optional MCP server, so AI coding tools can use the search.
12. An optional agent in `agent.py`: the Lab 6 graph with a conditional edge, so it can search a second time.

These additions do not replace the class RAG pipeline; they adapt the input data and product surface to the codebase-debugging use case.
