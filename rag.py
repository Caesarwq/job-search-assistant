"""
Job search engine — RAG core.

Pipeline:
  job postings (data/jobs_mail.json)  ->  text  ->  Ollama embeddings (bge-m3)
  query  ->  embedding  ->  cosine similarity  ->  filters  ->  top-k postings
  top-k postings + query  ->  Ollama LLM (qwen2.5:7b)  ->  explained answer
"""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import requests

def _load_env(path: Path) -> None:
    """Minimal .env reader (KEY=value lines), so no extra package is needed."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env(Path(__file__).parent / ".env")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
# Ollama's default context window is small; long emails and CVs would get cut off
NUM_CTX = int(os.getenv("NUM_CTX", "8192"))

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"          # your own data: CV, postings, tracker (not in git)
CACHE_DIR = DATA_DIR / "cache"
ALL = "All"


# ---------------------------------------------------------------- data loading
def load_jobs(path: str | Path) -> list[dict]:
    """Read job postings from a .json or .csv file."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            jobs = list(csv.DictReader(f))
    else:
        with open(path, encoding="utf-8") as f:
            jobs = json.load(f)

    for i, job in enumerate(jobs):
        job.setdefault("id", str(i + 1))
        job["id"] = str(job["id"])
        # skills may be a list or a comma-separated string like "Python, SQL"
        skills = job.get("skills", [])
        if isinstance(skills, str):
            skills = [s.strip() for s in skills.split(",") if s.strip()]
        job["skills"] = skills
    return jobs


def job_key(job: dict) -> str:
    """Stable identity of a posting (its link, or title|company)."""
    return job.get("url") or f"{job.get('title', '')}|{job.get('company', '')}".lower()


def job_to_text(job: dict, max_desc: int = 1500) -> str:
    """Text that gets embedded: title + company + location + skills + description."""
    return (
        f"{job.get('title', '')} — {job.get('company', '')}\n"
        f"City: {job.get('city', '')} | Work mode: {job.get('work_mode', '')} | "
        f"Level: {job.get('level', '')}\n"
        f"Skills: {', '.join(job['skills'])}\n"
        f"{job.get('description', '')[:max_desc]}"
    )


# Postings come from your Gmail job alerts (LinkedIn, Kariyer.net, ...), see mail_jobs.py
MAIL_JOBS_FILE = DATA_DIR / "jobs_mail.json"
SAMPLE_JOBS_FILE = BASE_DIR / "sample_jobs.json"   # fictional, only for trying the app


def default_data_files() -> list[Path]:
    """Files with real postings (empty list if there are none yet)."""
    files = []
    for path in [MAIL_JOBS_FILE]:
        try:
            if path.exists() and json.loads(path.read_text(encoding="utf-8")):
                files.append(path)          # skip missing or empty files
        except ValueError:
            pass
    return files


def load_all(paths) -> list[dict]:
    """Load and merge several posting files, dropping duplicates."""
    jobs, seen = [], set()
    for path in paths:
        try:
            batch = load_jobs(path)
        except (OSError, ValueError):
            continue
        for job in batch:
            key = (job.get("title", "").lower(), job.get("company", "").lower(), job.get("city", ""))
            if key not in seen:
                seen.add(key)
                jobs.append(job)
    return jobs


# ---------------------------------------------------------------- CV (PDF)
def read_pdf(path: str | Path) -> str:
    """Extract plain text from a PDF CV."""
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return text.strip()


PROFILE_PROMPT = """Read the CV below and return ONLY a JSON object with these keys:
"name": the person's name,
"level": one of "Intern", "Junior", "Mid", "Senior",
"roles": list of job titles this person is a good fit for,
"skills": list of technical skills (languages, frameworks, tools),
"experience": one sentence summarizing internships/work experience,
"education": one sentence about their education,
"preferences": any stated location/work-mode preferences, or "" if none.
Use only what is written in the CV. Do not invent anything.

CV:
"""


def extract_profile(cv_text: str) -> dict:
    """Ask the LLM to turn raw CV text into a structured profile."""
    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": LLM_MODEL, "stream": False, "format": "json",
              "options": {"temperature": 0, "num_ctx": NUM_CTX},
              "messages": [{"role": "user", "content": PROFILE_PROMPT + cv_text[:8000]}]},
        timeout=600,
    )
    r.raise_for_status()
    try:
        return json.loads(r.json()["message"]["content"])
    except (json.JSONDecodeError, KeyError):
        return {}


MY_CV = DATA_DIR / "my_cv.pdf"          # saved copy of the CV uploaded in the app
PROFILE_CACHE = CACHE_DIR / "profile.json"


def cv_path() -> Path | None:
    """The CV to use: CV_PATH from .env if set, else the one saved by the app."""
    custom = os.getenv("CV_PATH")
    for p in ([Path(custom)] if custom else []) + [MY_CV]:
        if p.exists():
            return p
    return None


def get_profile(path: Path | None = None) -> tuple[dict, str]:
    """Return (profile, cv_text) for the CV, re-reading it only when the file changed."""
    path = path or cv_path()
    if path is None:
        return {}, ""
    stamp = f"{path.resolve()}|{path.stat().st_mtime}|{LLM_MODEL}"
    try:
        cached = json.loads(PROFILE_CACHE.read_text(encoding="utf-8"))
        if cached.get("stamp") == stamp:
            return cached["profile"], cached["cv_text"]
    except (OSError, ValueError, KeyError):
        pass
    cv_text = read_pdf(path)
    profile = extract_profile(cv_text) if len(cv_text) >= 50 else {}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_CACHE.write_text(json.dumps(
        {"stamp": stamp, "profile": profile, "cv_text": cv_text}, ensure_ascii=False),
        encoding="utf-8")
    return profile, cv_text


def profile_to_query(p: dict) -> str:
    """Turn the structured profile into the search text shown in the search box."""
    def join(x):
        return ", ".join(x) if isinstance(x, list) else str(x or "")
    lines = [
        f"Looking for: {join(p.get('roles'))} ({p.get('level', '')} level)",
        f"Skills: {join(p.get('skills'))}",
        f"Experience: {p.get('experience', '')}",
        f"Education: {p.get('education', '')}",
    ]
    if p.get("preferences"):
        lines.append(f"Preferences: {p['preferences']}")
    return "\n".join(lines)


# ---------------------------------------------------------------- Ollama
def embed(texts: list[str], batch_size: int = 16) -> np.ndarray:
    """Turn texts into normalized vectors with Ollama's /api/embed."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        r = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": batch},
            timeout=300,
        )
        r.raise_for_status()
        vectors.extend(r.json()["embeddings"])
    arr = np.asarray(vectors, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return arr


def chat_stream(messages: list[dict]):
    """Stream the answer from Ollama's /api/chat piece by piece."""
    with requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": LLM_MODEL, "messages": messages, "stream": True,
              "options": {"temperature": 0.2, "num_ctx": NUM_CTX}},
        stream=True,
        timeout=600,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            yield data.get("message", {}).get("content", "")
            if data.get("done"):
                break


def check_ollama() -> str | None:
    """Is Ollama running and are the models pulled? Returns a message if not."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
    except requests.RequestException:
        return (f"Could not connect to Ollama ({OLLAMA_URL}). "
                "Open the Ollama app or run `ollama serve` in a terminal.")
    installed = {m["name"] for m in r.json().get("models", [])}
    installed |= {n.split(":")[0] for n in installed if n.endswith(":latest")}
    missing = [m for m in (EMBED_MODEL, LLM_MODEL) if m not in installed]
    if missing:
        return "Missing model(s): " + ", ".join(
            f"`ollama pull {m}`" for m in missing)
    return None


# ---------------------------------------------------------------- index
class JobIndex:
    def __init__(self, jobs: list[dict]):
        self.jobs = jobs
        self.texts = [job_to_text(j) for j in jobs]
        self.vectors = self._load_or_build()

    def _load_or_build(self) -> np.ndarray:
        # Reuse cached embeddings if neither the postings nor the model changed
        key = hashlib.sha1(
            (EMBED_MODEL + "\n".join(self.texts)).encode("utf-8")).hexdigest()[:16]
        cache = CACHE_DIR / f"emb_{key}.npy"
        if cache.exists():
            return np.load(cache)
        vectors = embed(self.texts)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for old in CACHE_DIR.glob("emb_*.npy"):   # keep only the current index
            try:
                old.unlink()
            except OSError:
                pass
        np.save(cache, vectors)
        return vectors

    def search(self, query: str, k: int = 5, city: str = ALL, work_mode: str = ALL,
               level: str = ALL, exclude: set | None = None) -> list[tuple[dict, float]]:
        if not self.jobs:
            return []
        q = embed([query])[0]
        scores = self.vectors @ q  # vectors are normalized, so dot product = cosine
        results = []
        for idx in np.argsort(-scores):
            job = self.jobs[idx]
            if city != ALL and job.get("city") != city:
                continue
            if work_mode != ALL and job.get("work_mode") != work_mode:
                continue
            if level != ALL and job.get("level") != level:
                continue
            if exclude and job_key(job) in exclude:
                continue
            results.append((job, float(scores[idx])))
            if len(results) >= k:
                break
        return results

    def options(self, field: str) -> list[str]:
        return [ALL] + sorted({j.get(field, "") for j in self.jobs if j.get(field)})


# ---------------------------------------------------------------- prompt
SYSTEM_PROMPT = """You are a career assistant helping someone find a job.
You will get the user's request and the job postings found by a search engine.
Rules:
- Use ONLY the postings given. Never invent postings.
- Cite each posting by its ID in brackets, e.g. [12].
- Rank them from best to worst match. For each, write 1-2 sentences on why it fits
  and which required skills the user may be missing.
- If none of them fit, say so clearly.
- Answer in English and keep it short."""


def build_messages(query: str, results: list[tuple[dict, float]]) -> list[dict]:
    context = "\n\n".join(
        f"[{job['id']}] (similarity: {score:.2f})\n{job_to_text(job)}"
        for job, score in results
    )
    user = f"User's request:\n{query}\n\nPostings found:\n{context}"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]
