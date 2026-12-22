# RepoSage architecture

```text
Local folder  or  public GitHub link (downloaded as a zip, then deleted)
        |
Loader: text files, with Python split into functions and classes (AST)
        + one document per Jupyter notebook cell
        |
RecursiveCharacterTextSplitter (1000 characters, 200 overlap) + real line numbers
        |
        +-------------------------------+
        |                               |
BM25 index                        Embeddings -> Chroma
exact names, code-aware words     meaning (Ollama or built-in MiniLM)
        |                               |
        +-------- 20 chunks each -------+
                        |
     merge (reciprocal rank fusion) + rules in ranking.py
                        |
                 best 4 chunks
                        |
LangGraph: START -> retrieve -> generate -> check_sources -> END
                        |
        CLI / Streamlit app / FastAPI        (the MCP server uses only the search)
```

## Why hybrid retrieval?

Code questions often contain exact names (`ACCESS_TOKEN_EXPIRE_MINUTES`, function names, error strings), where BM25 is strong. Embeddings help when the question describes the same idea in other words.

BM25 normally splits text at spaces, so `validate_bearer_header(authorization)` would be one word that no question contains. `code_tokens` splits identifiers into their parts and keeps the full name too.

## Why each line is stored once

An earlier version kept the whole file, each class and each function, so one line could be in three chunks. The 4 places in the evidence then often showed the same code. Now a function or method is one document, a class keeps its header and attributes, and everything between functions belongs to the file. Every line has exactly one place, and an index of Flask is 44% smaller.

## Why rules on top of the merged results?

A search score says how well the words or the meaning fit. It doesn't know that `tests/` rarely answers "how does this work?", or that a question about sessions is probably about `sessions.py`. `ranking.py` adds that in six short rules, each with its own test. They need no extra model, so they cost almost no time.

The ideas and the numbers in the first five rules come from [Semble](https://github.com/MinishLab/semble) (MIT licence). The sixth keeps a chunk that both searches put in their first two places, because on a small project the other rules could push out an obvious answer.

LangChain's `EnsembleRetriever` merges two lists in the same way, but it hides the scores that the rules need.

## Rebuilding an index

Each build writes to a new Chroma collection. The saved index switches to it only when the build has finished, and the old collection is deleted after that. A failed build therefore leaves the working index alone, and the web app can rebuild while it is running.

## Checking the answer

The model returns a fixed structure (Pydantic). `check_sources` then compares every source it names with the retrieved evidence. Names that don't appear there are listed separately as unverified. This catches invented files, but it does not prove that the rest of the answer is right.

## The agent

`agent.py` adds a loop to the graph:

```text
START -> search -> choose -> generate -> check_sources -> END
                     |  ^
                     v  |
                  look_again   (once at most)
```

The language model makes two decisions in `choose`: which results to use, and whether something is missing. Everything else is ordinary code. The model can only pick numbers from a list and name things to search for, so it can't run anything or read other files, and there are never more than 3 model calls. If its choice makes no sense, the search order is used.

It isn't a free tool-calling loop, because those are harder to test and can use many calls. It is off by default for the same reason: one call is quicker, and a free limit lasts longer.

## Time and tokens

`steps.py` runs the graph with `stream` and not `invoke`, so it hears from every step as it finishes. It times each one and reads the token count that LangChain collects from the model's own reply. The steps themselves don't know they are being measured. Nothing is stored or sent anywhere.

## Two separate scores

`evaluate.py` scores the search and `evaluate_answers.py` scores the written answers. They are separate because a wrong answer has two possible causes: the search missed the right file, or the model misread it. The answer score records whether the right file was retrieved, so the two can be told apart.

The answer score uses text rules (is this fact in the answer?) and not a second language model as judge. That makes it free and repeatable. The cost is that a right answer in unexpected words can be marked wrong.

## The MCP server

`mcp_server.py` offers the search to AI coding tools, and leaves the answer to the model they already use. It is a separate file with its own requirements, because the MCP package needs Python 3.11 and the rest of RepoSage still runs on 3.10. It can't change files, it refuses paths outside the indexed repository, and it tells the tool that results are data and not instructions.

## Privacy and safety

- With Ollama, code, questions and answers stay on your computer. Chroma's usage reporting is turned off.
- With `GROQ_API_KEY` set and Ollama not running, the question and the retrieved chunks are sent to Groq.
- `.env` files, common credential files and files that contain a private key are not indexed.
- The public web app only reads the bundled example and public GitHub repositories. It can't read folders on the server.
