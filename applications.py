"""
Application helpers: tracker, application pack, Gmail drafts and job alert links.

Nothing here ever SENDS an email or submits an application. Drafts are saved
to your Gmail "Drafts" folder; you review them and press Send yourself.
"""

import imaplib
import json
import os
import re
import time
from datetime import date
from email.message import EmailMessage
from email.utils import make_msgid
from pathlib import Path

import requests

import rag

TRACKER_FILE = rag.DATA_DIR / "tracker.json"
STATUSES = ["New", "Saved", "Applied", "Interview", "Offer", "Rejected", "Skipped"]
ACTIVE = {"New", "Saved", "Applied", "Interview"}


# ---------------------------------------------------------------- tracker
job_key = rag.job_key

# Which jobs count as "my field" and how good a fit must be to be kept (both in .env)
TARGET_FIELD = os.getenv(
    "TARGET_FIELD",
    "computer engineering: software development (backend, frontend, mobile, full stack), "
    "AI/ML and data, cloud/DevOps, cybersecurity, embedded systems and hardware design, "
    "QA/test automation, IT/systems/network engineering, game development")
MIN_FIT = int(os.getenv("MIN_FIT", "50"))
FIELD_CACHE = rag.CACHE_DIR / "field_check.json"


def load_tracker() -> dict:
    try:
        return json.loads(TRACKER_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_tracker(data: dict) -> None:
    TRACKER_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = TRACKER_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(TRACKER_FILE)


def add_job(data: dict, job: dict, status: str = "New", pack: dict | None = None) -> str:
    """Add a job if it is not tracked yet. Returns its key."""
    key = job_key(job)
    if key not in data:
        data[key] = {"job": job, "status": status, "added": str(date.today()),
                     "applied": "", "notes": "", "pack": pack, "draft_to": ""}
    elif pack is not None:
        data[key]["pack"] = pack
    return key


def remove(data: dict, key: str) -> None:
    data.pop(key, None)


def set_status(data: dict, key: str, status: str) -> None:
    entry = data[key]
    entry["status"] = status
    if status == "Applied" and not entry.get("applied"):
        entry["applied"] = str(date.today())


# ---------------------------------------------------------------- field check
FIELD_PROMPT = """A computer engineering graduate wants ONLY jobs and internships in this field:
{field}

For each numbered posting below, decide whether it is a job in that field.
NOT in the field: couriers, drivers, delivery, warehouse/logistics staff, retail and store
staff, sales and business development, call center / non-technical customer service,
accounting/finance, HR, marketing, hospitality, manual labour, and any other role whose
main work is not technical computing work.
Return ONLY JSON: {"relevant": [numbers of the postings that ARE in the field]}

Postings:
{items}"""


def _load_field_cache() -> dict:
    try:
        return json.loads(FIELD_CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def known_off_field() -> set:
    """Keys of postings already classified as outside the target field."""
    return {k for k, v in _load_field_cache().items() if v is False}


def check_field(jobs: list[dict], batch: int = 25, log=print) -> dict:
    """Return {job_key: True/False} for 'is this in my field?', asking the LLM in batches.

    Results are cached, so each posting is only checked once. If the LLM answer
    cannot be read, those postings are left unknown (and kept)."""
    cache = _load_field_cache()
    todo = [j for j in jobs if job_key(j) not in cache]
    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]
        items = "\n".join(
            f"{i}. {j['title']} — {j.get('company', '')}. "
            f"{(j.get('description') or '')[:160].replace(chr(10), ' ')}"
            for i, j in enumerate(part, 1))
        prompt = FIELD_PROMPT.replace("{field}", TARGET_FIELD).replace("{items}", items)
        try:
            r = requests.post(
                f"{rag.OLLAMA_URL}/api/chat",
                json={"model": rag.LLM_MODEL, "stream": False, "format": "json",
                      "options": {"temperature": 0, "num_ctx": rag.NUM_CTX},
                      "messages": [{"role": "user", "content": prompt}]},
                timeout=600)
            r.raise_for_status()
            ids = json.loads(r.json()["message"]["content"]).get("relevant", [])
            ids = {int(x) for x in ids if str(x).strip().isdigit()}
        except Exception as exc:
            log(f"  field check failed for {len(part)} postings: {exc}")
            continue
        for i, j in enumerate(part, 1):
            cache[job_key(j)] = i in ids
    if todo:
        rag.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        FIELD_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return {job_key(j): cache.get(job_key(j), True) for j in jobs}


# ---------------------------------------------------------------- application pack
PACK_PROMPT = """You help a student apply for jobs and internships.
Compare the candidate with the job posting and return ONLY a JSON object:
{
 "fit_score": integer 0-100 (how well the candidate fits this posting),
 "why": "2-3 sentences on why it fits or not",
 "missing_skills": ["skills the posting asks for that the CV does not show"],
 "cv_highlights": ["things from the CV to put forward for this posting"],
 "cover_letter": "the cover letter text"
}
Rules:
- Use ONLY facts from the candidate's CV. Never invent experience, grades, projects or skills.
- Cover letter: 150-220 words, addressed to the hiring team at the company, written in
  the same language as the posting (English if unclear), signed with the candidate's name.
  No placeholders in square brackets.
- If the posting has few details, keep the letter about the role and the company in
  general and do not claim to know details you were not given.

CANDIDATE PROFILE:
{profile}

CANDIDATE CV (text):
{cv}

JOB POSTING:
{job}"""


def make_pack(job: dict, profile: dict, cv_text: str) -> dict:
    prompt = (PACK_PROMPT
              .replace("{profile}", json.dumps(profile, ensure_ascii=False))
              .replace("{cv}", cv_text[:4000])
              .replace("{job}", rag.job_to_text(job, max_desc=3000)))
    r = requests.post(
        f"{rag.OLLAMA_URL}/api/chat",
        json={"model": rag.LLM_MODEL, "stream": False, "format": "json",
              "options": {"temperature": 0.3, "num_ctx": rag.NUM_CTX},
              "messages": [{"role": "user", "content": prompt}]},
        timeout=900,
    )
    r.raise_for_status()
    try:
        pack = json.loads(r.json()["message"]["content"])
    except (ValueError, KeyError, TypeError):
        pack = {}
    try:
        pack["fit_score"] = max(0, min(100, int(pack.get("fit_score", 0))))
    except (TypeError, ValueError):
        pack["fit_score"] = 0
    for k in ("missing_skills", "cv_highlights"):
        if not isinstance(pack.get(k), list):
            pack[k] = [str(pack[k])] if pack.get(k) else []
    pack.setdefault("why", "")
    pack.setdefault("cover_letter", "")
    pack["emails"] = find_apply_emails(job)
    pack["made"] = str(date.today())
    return pack


def pack_markdown(entry: dict) -> str:
    job, pack = entry["job"], entry.get("pack") or {}
    title = f"[{job['title']}]({job['url']})" if job.get("url") else job["title"]
    md = [f"### {title}",
          f"**{job.get('company', '')}** · {job.get('city', '')} · {job.get('work_mode', '')} · "
          f"{job.get('level', '')}" + (f" · via {job['source']}" if job.get("source") else ""),
          f"Status: **{entry['status']}** · added {entry.get('added', '')}"
          + (f" · applied {entry['applied']}" if entry.get("applied") else "")]
    if pack:
        md.append(f"**Fit: {pack.get('fit_score', 0)}/100** — {pack.get('why', '')}")
        if pack.get("missing_skills"):
            md.append("**Missing / weaker:** " + ", ".join(pack["missing_skills"]))
        if pack.get("cv_highlights"):
            md.append("**Put forward from your CV:** " + ", ".join(pack["cv_highlights"]))
        if pack.get("emails"):
            md.append("**Apply by email:** " + ", ".join(pack["emails"]))
    else:
        md.append("_No application pack yet. Press **Prepare application**._")
    return "\n\n".join(md)


# ---------------------------------------------------------------- job alert links
def alert_searches(profile: dict, extra: str = "") -> list[str]:
    """Search phrases for job alerts: roles from the CV profile plus your own extra lines."""
    level = (profile.get("level") or "").strip()
    prefix = {"Intern": "Intern", "Junior": "Junior"}.get(level, "")
    phrases = []
    for role in (profile.get("roles") or [])[:6]:
        role = str(role).strip()
        if not role:
            continue
        if prefix and prefix.lower() not in role.lower():
            role = f"{role} {prefix}" if prefix == "Intern" else f"{prefix} {role}"
        phrases.append(role)
    phrases += [l.strip() for l in (extra or "").splitlines() if l.strip()]
    seen, out = set(), []
    for p in phrases:
        if p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    return out


def alert_links_markdown(phrases: list[str], location: str) -> str:
    from urllib.parse import quote
    if not phrases:
        return "_No searches yet. Upload your CV in the Search tab, or type searches above._"
    rows = ["| Search | LinkedIn | Kariyer.net |", "|---|---|---|"]
    for p in phrases:
        li = ("https://www.linkedin.com/jobs/search/?keywords=" + quote(p)
              + ("&location=" + quote(location) if location else ""))
        kn = "https://www.kariyer.net/is-ilanlari?kw=" + quote(p)
        rows.append(f"| {p} | [Open search ↗]({li}) | [Open search ↗]({kn}) |")
    rows.append("")
    rows.append("Open each search, check the location, then turn on **Get job alerts for this "
                "search** (LinkedIn) or press **İş Alarmı Kur** (Kariyer.net). "
                "Manage them later at linkedin.com/jobs/jam and kariyer.net/kayitli-aramalar.")
    return "\n".join(rows)


# ---------------------------------------------------------------- email address in posting
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_SKIP = ("noreply", "no-reply", "donotreply", "example.", "linkedin.com", "indeed.com",
         "kariyer.net", "glassdoor", "privacy", "unsubscribe", "support@")


def find_apply_emails(job: dict) -> list[str]:
    text = " ".join(str(job.get(k, "")) for k in ("description", "title"))
    found = []
    for e in _EMAIL.findall(text):
        e = e.strip(".").lower()
        if not any(s in e for s in _SKIP) and e not in found:
            found.append(e)
    return found[:3]


# ---------------------------------------------------------------- Gmail drafts
def _gmail():
    import mail_jobs  # reuses its .env handling and login checks
    return mail_jobs.gmail_connect()


def _folder(imap, flag: str, fallback: str) -> str:
    _, folders = imap.list()
    for raw in folders or []:
        line = raw.decode(errors="ignore")
        if flag in line:
            return line.rsplit(' "/" ', 1)[-1]
    return fallback


def create_draft(to: str, subject: str, body: str, attachment: Path | None = None,
                 attachment_name: str | None = None) -> None:
    """Save an email as a Gmail DRAFT (never sends it)."""
    me = os.getenv("GMAIL_ADDRESS", "")
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = me, to, subject
    msg["Message-ID"] = make_msgid()
    msg.set_content(body)
    if attachment and attachment.exists():
        msg.add_attachment(attachment.read_bytes(), maintype="application", subtype="pdf",
                           filename=attachment_name or attachment.name)
    imap = _gmail()
    try:
        drafts = _folder(imap, "\\Drafts", '"[Gmail]/Drafts"')
        status, _ = imap.append(drafts, "\\Draft",
                                imaplib.Time2Internaldate(time.time()), msg.as_bytes())
        if status != "OK":
            raise RuntimeError("Gmail did not accept the draft.")
    finally:
        imap.logout()


def draft_for(entry: dict, to: str, profile: dict) -> None:
    job, pack = entry["job"], entry.get("pack") or {}
    name = profile.get("name") or ""
    subject = f"Application: {job['title']}" + (f" – {name}" if name else "")
    safe = re.sub(r"[^\w]+", "_", name, flags=re.UNICODE).strip("_")
    create_draft(to, subject, pack.get("cover_letter", ""), rag.cv_path(),
                 f"{safe}_CV.pdf" if safe else "CV.pdf")
    entry["draft_to"] = to
