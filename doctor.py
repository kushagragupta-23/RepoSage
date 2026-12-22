"""Check the setup and say what RepoSage will use."""
import shutil
import subprocess
import sys
from pathlib import Path

print("Python:", sys.version.split()[0])
print("Project:", Path(__file__).resolve().parent)

try:
    import rag_pipeline as rp
except Exception as exc:
    sys.exit(f"Pipeline import failed: {type(exc).__name__}: {exc}")

running = rp.ollama_is_running()
print("Ollama:", "running" if running else "not running")
if running and shutil.which("ollama"):
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=10)
    print(result.stdout.strip() or result.stderr.strip())

chat = rp.chat_provider()
chat_model = {"ollama": rp.OLLAMA_CHAT_MODEL, "groq": rp.GROQ_CHAT_MODEL}.get(chat, "none, answers will list evidence only")
embedding = rp.embedding_provider()
print(f"Answers: {chat} ({chat_model})")
print(f"Embeddings: {embedding} ({rp.OLLAMA_EMBED_MODEL if embedding == 'ollama' else rp.LOCAL_EMBED_MODEL})")
print("Index:", rp.index_info() or "NOT BUILT - run python ingest.py")
