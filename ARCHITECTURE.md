# RepoSage architecture

```text
Local folder  or  public GitHub link (downloaded as a zip, then deleted)
        |
Loader: text files + one extra document per Python function/class (AST)
        + one document per Jupyter notebook cell
        |
RecursiveCharacterTextSplitter (1000 characters, 200 overlap) + real line numbers
        |
        +-------------------------------+
        |                               |
BM25 index                        Embeddings -> Chroma
exact names, code-aware words     meaning (Ollama or built-in MiniLM)
        |                               |
        +--- EnsembleRetriever (0.7 / 0.3) ---+
                        |
                 best 4 chunks
                        |
LangGraph: START -> retrieve -> generate -> check_sources -> END
                        |
        CLI / Streamlit app / FastAPI
```

## Why hybrid retrieval?

Code questions often contain exact names (`ACCESS_TOKEN_EXPIRE_MINUTES`, function names, error strings), where BM25 is strong. Embeddings help when the question describes the same idea in other words.

BM25 normally splits text at spaces, so `validate_bearer_header(authorization)` would be one word that no question contains. `code_tokens` splits identifiers into their parts and keeps the full name too.

## Rebuilding an index

Each build writes to a new Chroma collection. The saved index switches to it only when the build has finished, and the old collection is deleted after that. A failed build therefore leaves the working index alone, and the web app can rebuild while it is running.

## Checking the answer

The model returns a fixed structure (Pydantic). `check_sources` then compares every source it names with the retrieved evidence. Names that don't appear there are listed separately as unverified. This catches invented files, but it does not prove that the rest of the answer is right.

## Two separate scores

`evaluate.py` scores the search and `evaluate_answers.py` scores the written answers. They are separate because a wrong answer has two possible causes: the search missed the right file, or the model misread it. The answer score records whether the right file was retrieved, so the two can be told apart.

The answer score uses text rules (is this fact in the answer?) and not a second language model as judge. That makes it free and repeatable. The cost is that a right answer in unexpected words can be marked wrong.

## Privacy and safety

- With Ollama, code, questions and answers stay on your computer. Chroma's usage reporting is turned off.
- With `GROQ_API_KEY` set and Ollama not running, the question and the retrieved chunks are sent to Groq.
- `.env` files, common credential files and files that contain a private key are not indexed.
- The public web app only reads the bundled example and public GitHub repositories. It can't read folders on the server.
