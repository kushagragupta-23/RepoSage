<p align="center"><img src="docs/assets/banner.svg" width="100%" alt="RepoSage: ask your codebase a question and get the exact files and lines"></p>

<p align="center">
<a href="https://github.com/kushagragupta-23/RepoSage/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/kushagragupta-23/RepoSage/actions/workflows/tests.yml/badge.svg"></a>
<img alt="Python 3.10 to 3.13" src="https://img.shields.io/badge/Python%203.10%20to%203.13-1F5444?style=flat-square&logo=python&logoColor=white">
<img alt="LangChain" src="https://img.shields.io/badge/LangChain-1F5444?style=flat-square&logo=langchain&logoColor=white">
<img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-1F5444?style=flat-square&logo=langgraph&logoColor=white">
<img alt="Chroma" src="https://img.shields.io/badge/Chroma-1F5444?style=flat-square">
<img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-1F5444?style=flat-square&logo=fastapi&logoColor=white">
<img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-1F5444?style=flat-square&logo=streamlit&logoColor=white">
<img alt="Ollama" src="https://img.shields.io/badge/Ollama-1F5444?style=flat-square&logo=ollama&logoColor=white">
<img alt="License MIT" src="https://img.shields.io/badge/License%20MIT-FF6B4A?style=flat-square">
</p>

<p align="center"><b><a href="#try-it">Try it</a> &nbsp;·&nbsp; <a href="#features">Features</a> &nbsp;·&nbsp; <a href="#how-it-works">How it works</a> &nbsp;·&nbsp; <a href="#results">Results</a> &nbsp;·&nbsp; <a href="#hosting">Host it free</a></b></p>

New to a codebase, you spend the first hours finding out where things are. RepoSage reads the code, docs, logs and notebooks for you, answers your question from the parts that matter, and checks that every source it names is real.

```text
$ python cli.py "Which function stops inactive users?"

OBSERVED EVIDENCE
- src/user_service.py:17-20 (require_active_user)
- src/auth.py:5-14 (create_access_token)
- docs/api_reference.md:1-9
- src/user_service.py:10-14 (get_user_by_id)
```

<sub>Real output on the bundled example, shortened, with no language model connected. With one, you also get a written answer.</sub>

<a id="features"></a>

## <img src="docs/assets/icons/check.svg" width="34" align="top" alt=""> Features

<table>
<tr>
<td width="33%" valign="top"><img src="docs/assets/icons/search.svg" width="48" alt=""><br><b>Search built for code</b><br>Keywords and meaning together. It knows that <code>validate_bearer_header</code> is about validating a header.</td>
<td width="33%" valign="top"><img src="docs/assets/icons/function.svg" width="48" alt=""><br><b>Functions, not just files</b><br>Python is parsed, so a question about a function can find that function and its line numbers.</td>
<td width="33%" valign="top"><img src="docs/assets/icons/shield.svg" width="48" alt=""><br><b>Checked sources</b><br>If the model names a file that isn't in the evidence, the answer says so.</td>
</tr>
<tr>
<td width="33%" valign="top"><img src="docs/assets/icons/notebook.svg" width="48" alt=""><br><b>Jupyter notebooks</b><br>Every cell is searchable, and answers name the exact cell.</td>
<td width="33%" valign="top"><img src="docs/assets/icons/link.svg" width="48" alt=""><br><b>Any public GitHub repo</b><br>Paste a link in the web app and ask about it.</td>
<td width="33%" valign="top"><img src="docs/assets/icons/laptop.svg" width="48" alt=""><br><b>Private or hosted</b><br>With Ollama, everything stays on your computer. Without it, a built-in model does the search and Groq can write the answers.</td>
</tr>
</table>

<a id="how-it-works"></a>

## <img src="docs/assets/icons/flow.svg" width="34" align="top" alt=""> How it works

<p align="center"><img src="docs/assets/how-it-works.svg" width="100%" alt="The repository is split into functions, cells and text. Keyword and meaning search each look for the question, the best 4 parts go to a language model, and its sources are checked before you see the answer."></p>

The design choices are explained in [ARCHITECTURE.md](ARCHITECTURE.md).

| File | What it does |
|---|---|
| `repo_loader.py` | Reads files, functions, classes and notebook cells, and skips secrets |
| `rag_pipeline.py` | Splitting, indexing, search, answering and the source check |
| `ranking.py` | Puts the best search results first |
| `github_source.py` | Downloads a public repository safely |
| `agent.py` | Optional: judges the results and searches again if something is missing |
| `steps.py` | Notes the time and tokens of each step |
| `app.py`, `cli.py`, `api.py` | Web app, command line and HTTP API |
| `mcp_server.py` | Lets AI coding tools use the search |
| `evaluate.py`, `evaluate_answers.py` | Score the search and the written answers |

<a id="try-it"></a>

## <img src="docs/assets/icons/rocket.svg" width="34" align="top" alt=""> Try it

You need Python 3.10 to 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app opens with a small example project. The first start downloads the search model (about 80 MB).

For written answers, choose one:

- **Fully local:** install [Ollama](https://ollama.com), then run `ollama pull qwen3:8b` and `ollama pull nomic-embed-text`. A GPU helps. On Windows, `setup_windows.ps1` does the whole setup.
- **Hosted:** copy `.env.example` to `.env` and add a `GROQ_API_KEY`.

`python doctor.py` shows which models RepoSage will use.

Every answer has a **Steps** tab with what was done, how long each step took and how many tokens the language model used. The command line and the API give the same numbers.

### On the command line, or as an API

```bash
python ingest.py --repo path/to/your/project    # again after you update RepoSage
python cli.py "Which files implement authentication?"
uvicorn api:app                  # docs at http://127.0.0.1:8000/docs
```

The API can index any folder it is given, so run it only on your own computer.

### Search in several steps

Normally RepoSage searches once and makes one call to the language model. Turn on **Search in several steps** in the app, or add `--agent` on the command line, and a small agent does more:

1. It gets the 20 best results and lets the model choose the 4 that matter.
2. If something is missing, it looks up functions by name or searches again in other words, once.
3. It writes the answer, and the source check runs as usual.

```bash
python cli.py "Why could the database connection time out?" --agent
```

This takes 2 or 3 model calls, so it is slower and uses up a free limit faster. Whether it gives better answers hasn't been measured yet. `python evaluate_answers.py --agent` scores it with your own model.

### Inside an AI coding tool

RepoSage can also be an [MCP](https://modelcontextprotocol.io) server. Then the assistant in your editor can search the repository you indexed. This part is optional and needs Python 3.11 or newer.

```bash
pip install -r requirements-mcp.txt
python ingest.py --repo path/to/your/project
```

For Cursor, put this in `.cursor/mcp.json`, with your own paths. VS Code uses `.vscode/mcp.json` and the word `servers` in place of `mcpServers`.

```json
{
  "mcpServers": {
    "reposage": {
      "command": "path/to/RepoSage/.venv/bin/python",
      "args": ["path/to/RepoSage/mcp_server.py"]
    }
  }
}
```

On Windows the command ends in `.venv\\Scripts\\python.exe`. The assistant gets two tools: `search_code` finds the best parts for a question, and `list_symbols` lists the functions in a file. Both only read. The text they return goes to the model your editor uses.

<a id="results"></a>

## <img src="docs/assets/icons/chart.svg" width="34" align="top" alt=""> Results

<p align="center"><img src="docs/assets/results.svg" width="100%" alt="Right file found in the top 4 results on 50 questions about Flask: RepoSage 44, without the ordering rules 41, meaning only 39, keyword only 38"></p>

### Search

Each test asks whether a right file is among the 4 parts that are returned.

| Questions | Keywords only | Meaning only | RepoSage | Previous version |
|---|---|---|---|---|
| [Flask](https://github.com/pallets/flask) 3.1.0, 50 questions | 38 | 39 | **44** | 40 |
| requests, httpx, starlette and click, 82 questions | 47 | 63 | **74** | 44 |
| The bundled example, 20 questions | 18 | 13 | **19** | 18 |

What changed since the previous version:

- **No repeated lines:** each line of Python is stored once, in the function or class it belongs to. Flask went from 3,669 parts to 2,067, so the results repeat less. Together with quicker embedding, indexing requests dropped from 58 to 23 seconds on the same computer.
- **Ordering rules:** the two searches suggest 20 parts each, and a few plain rules in [`ranking.py`](ranking.py) pick the best 4. For example, a file whose name is in the question moves up, and tests move down.

How far to trust these numbers:

- The Flask questions were written before any search was run on them. Four more right answers out of 50 could still be luck.
- Several versions of the search were compared on these same questions, so small differences between them mean little.
- The 82 questions come from the benchmark of [Semble](https://github.com/MinishLab/semble), and so do the ideas behind the ordering rules. That gives RepoSage an advantage on them.
- Finding the right function is harder than finding the right file. On Flask it works for 25 of 35 questions, and the previous version managed 23.
- The weak spot is a question that describes code in other words: 12 of 18 on Flask.

A third search, over a short description of every function, was tried and left out. It found no more right files, needed a second index, and pushed out answers from docs and settings.

All numbers use the built-in all-MiniLM-L6-v2 embeddings. Results with `nomic-embed-text` will differ.

```bash
python evaluate.py                          # 20 questions, seconds
python evaluate.py --dataset flask          # 50 questions, a few minutes
python evaluate.py --dataset open-source    # 82 questions on four projects, several minutes
```

### Written answers

`python evaluate_answers.py` asks 16 questions about the bundled example and scores what the language model writes:

- **Facts found:** does the answer contain the facts a right answer needs?
- **Admitted gaps:** 4 questions can't be answered from the repository. Does the model say so?
- **Sources in evidence:** did the model name only sources it was given?

It needs Ollama or a Groq key. No score is published here yet, because it depends on the model you use.

<a id="hosting"></a>

## <img src="docs/assets/icons/cloud.svg" width="34" align="top" alt=""> Put it online for free

The app is ready for [Streamlit Community Cloud](https://streamlit.io/cloud):

1. Sign in there with GitHub and choose **Create app**.
2. Pick this repository, the `main` branch and `app.py`. Choose Python 3.12 under the advanced settings.
3. For written answers, add `GROQ_API_KEY = "your key"` under **Secrets**. Never commit the key.

A free app goes to sleep after 12 hours without visitors and wakes up when someone opens it. If Groq's free limit is reached, the app shows the search results without a written answer.

<a id="tests"></a>

## <img src="docs/assets/icons/shield.svg" width="34" align="top" alt=""> Tests

```bash
pytest -q
```

The tests cover loading, splitting, rebuilding, every search method, each ordering rule, each decision of the agent, the step report, the source check, the answer scoring, the API, the MCP server and the web app. They run offline against a stand-in for Ollama's API. GitHub Actions runs them on Python 3.10, 3.12 and 3.13, and fails if the search score drops below 16 of 20.

<a id="limits"></a>

## <img src="docs/assets/icons/limits.svg" width="34" align="top" alt=""> Limits

- It reads code and logs. It can't see what a program does while running.
- Function-level search is for Python. Other languages are searched as text. Saved notebook outputs are not read.
- The hosted app accepts repositories up to 4,000 chunks.
- The source check catches invented files and names, not every wrong statement.

<a id="course"></a>

## <img src="docs/assets/icons/notebook.svg" width="34" align="top" alt=""> Course background

RepoSage began as a course project, and the pipeline still follows the class labs step by step. [docs/SIR_CODE_MAPPING.md](docs/SIR_CODE_MAPPING.md) shows which lab each part comes from, and [the notebook](RepoSage_Sir_Style_RAG.ipynb) walks through it in the same order.

---

<p align="center">Released under the <a href="LICENSE">MIT license</a>. The ordering rules and 82 of the test questions build on <a href="https://github.com/MinishLab/semble">Semble</a>, <a href="evaluation/SEMBLE_LICENSE.txt">also MIT</a>.</p>
