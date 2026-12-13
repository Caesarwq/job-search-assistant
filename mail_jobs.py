"""
Read job alert emails from Gmail and turn them into job postings.

  Gmail (IMAP, read-only)  ->  alert emails from senders in mail_senders.txt
  email HTML  ->  text with numbered links  ->  LLM extracts postings as JSON
  ->  data/jobs_mail.json  (merged, de-duplicated; app.py picks it up automatically)

Setup: copy .env.example to .env and fill in your Gmail address and an
App Password (see README). The mailbox is opened READ-ONLY: nothing is
deleted, moved or marked as read.

Usage:
  python mail_jobs.py            # last 14 days
  python mail_jobs.py --days 30
  python mail_jobs.py --reset    # forget processed emails and re-read them
"""

import argparse
import email
import email.message
import email.utils
import imaplib
import json
import os
import re
from datetime import datetime
from email.policy import default as default_policy
from html.parser import HTMLParser
from pathlib import Path

import requests

import rag

BASE_DIR = rag.BASE_DIR
OUT_FILE = rag.DATA_DIR / "jobs_mail.json"
SEEN_FILE = rag.CACHE_DIR / "mail_seen.json"
SENDERS_FILE = BASE_DIR / "mail_senders.txt"
CHUNK_CHARS = 6000


# ---------------------------------------------------------------- small helpers
TR_CITIES = {
    "istanbul": "Istanbul", "ankara": "Ankara", "izmir": "Izmir",
    "kocaeli": "Kocaeli", "gebze": "Kocaeli", "bursa": "Bursa",
    "antalya": "Antalya", "eskisehir": "Eskisehir", "konya": "Konya",
    "kayseri": "Kayseri", "adana": "Adana", "trabzon": "Trabzon",
    "sakarya": "Sakarya", "gaziantep": "Gaziantep",
}
TR_WORDS = ("turkey", "turkiye")

SKILLS = [
    "Python", "Java", "C++", "C#", "Golang", "Rust", "Kotlin", "Swift", "JavaScript",
    "TypeScript", "PHP", "Ruby", "Scala", "SQL", "React", "Angular", "Vue", "Node.js",
    "Next.js", "Django", "Flask", "FastAPI", "Spring", ".NET", "Flutter", "React Native",
    "PostgreSQL", "MySQL", "MongoDB", "Redis", "Elasticsearch", "Kafka", "RabbitMQ",
    "Spark", "Airflow", "dbt", "Snowflake", "BigQuery", "AWS", "Azure", "GCP",
    "Docker", "Kubernetes", "Terraform", "Linux", "CI/CD", "Git", "GraphQL", "gRPC",
    "Microservices", "PyTorch", "TensorFlow", "scikit-learn", "Pandas", "LLM", "RAG",
    "NLP", "Computer Vision", "Machine Learning", "Deep Learning", "MLOps",
    "LangChain", "OpenAI", "Power BI", "Tableau", "Figma", "Selenium", "Cypress",
    "Unity", "Embedded", "Security", "SIEM", "Penetration Testing",
]


def norm(s: str) -> str:
    """Lower-case with Turkish letters folded to ASCII (İstanbul -> istanbul)."""
    s = (s or "").replace("İ", "i").replace("I", "i").lower()
    return s.translate(str.maketrans("ıöüşçğâ", "iouscga"))


def find_city(location: str) -> str | None:
    loc = norm(location)
    for key, city in TR_CITIES.items():
        if key in loc:
            return city
    if any(w in loc for w in TR_WORDS):
        return "Turkey (other)"
    return None


def guess_level(title: str) -> str:
    t = norm(title)
    if re.search(r"\b(intern|internship|stajyer|trainee)\b", t):
        return "Intern"
    if re.search(r"\b(junior|jr|entry|graduate|new grad|associate)\b", t):
        return "Junior"
    if re.search(r"\b(senior|sr|lead|principal|staff|head|manager|director|architect|kidemli)\b", t):
        return "Senior"
    return "Mid"


def guess_skills(text: str, tags=()) -> list[str]:
    found = [t for t in tags if t]
    low = " " + (text or "").lower() + " "
    for skill in SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])"
        if skill not in found and re.search(pattern, low):
            found.append(skill)
    return found[:15]



# ---------------------------------------------------------------- config
def read_senders() -> list[str]:
    if not SENDERS_FILE.exists():
        return []
    return [l.split("#", 1)[0].strip() for l in SENDERS_FILE.read_text(encoding="utf-8").splitlines()
            if l.split("#", 1)[0].strip()]


# ---------------------------------------------------------------- Gmail
def gmail_connect() -> imaplib.IMAP4_SSL:
    user = os.getenv("GMAIL_ADDRESS")
    password = os.getenv("GMAIL_APP_PASSWORD", "").replace(" ", "")
    if not user or not password:
        raise SystemExit("Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD in the .env file "
                         "(see .env.example and the README).")
    imap = imaplib.IMAP4_SSL("imap.gmail.com")
    try:
        imap.login(user, password)
    except imaplib.IMAP4.error:
        raise SystemExit("Gmail login failed. Use an App Password (not your normal password) "
                         "and make sure 2-Step Verification is on.")
    return imap


def select_all_mail(imap: imaplib.IMAP4_SSL) -> None:
    """Open 'All Mail' (its name depends on the Gmail language) read-only, else INBOX."""
    _, folders = imap.list()
    for raw in folders or []:
        line = raw.decode(errors="ignore")
        if "\\All" in line:
            name = line.rsplit(' "/" ', 1)[-1]
            if imap.select(name, readonly=True)[0] == "OK":
                return
    imap.select("INBOX", readonly=True)


def search_alerts(imap, senders: list[str], days: int) -> list[bytes]:
    """Use Gmail's own search syntax (X-GM-RAW) to find alert emails."""
    query = f'from:({" OR ".join(senders)}) newer_than:{days}d'
    status, data = imap.uid("SEARCH", "X-GM-RAW", f'"{query}"')
    if status != "OK" or not data or not data[0]:
        return []
    return data[0].split()


def fetch_message(imap, uid: bytes) -> email.message.EmailMessage | None:
    status, data = imap.uid("FETCH", uid, "(BODY.PEEK[])")  # PEEK: don't mark as read
    for part in data or []:
        if isinstance(part, tuple):
            return email.message_from_bytes(part[1], policy=default_policy)
    return None


# ---------------------------------------------------------------- email -> text
class _LinkText(HTMLParser):
    """HTML to plain text where each link becomes a short id like [L3]."""
    SKIP = {"style", "script", "head", "title"}
    BLOCK = {"p", "div", "tr", "li", "br", "h1", "h2", "h3", "h4", "table", "td"}

    def __init__(self):
        super().__init__()
        self.out, self.links, self._href, self._skip = [], [], None, 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        if tag in self.BLOCK:
            self.out.append("\n")
        if tag == "a":
            href = dict(attrs).get("href", "") or ""
            self._href = href if href.startswith("http") else None

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag == "a" and self._href:
            self.links.append(self._href)
            self.out.append(f" [L{len(self.links)}] ")
            self._href = None

    def handle_data(self, data):
        if not self._skip:
            self.out.append(data)


def email_to_text(msg) -> tuple[str, list[str]]:
    body = msg.get_body(preferencelist=("html", "plain"))
    content = body.get_content() if body else ""
    if body is not None and body.get_content_type() == "text/html":
        parser = _LinkText()
        parser.feed(content)
        text, links = "".join(parser.out), parser.links
    else:  # plain text: number the raw URLs
        links = []

        def repl(m):
            links.append(m.group(0))
            return f"[L{len(links)}]"
        text = re.sub(r"https?://\S+", repl, content)
    text = re.sub(r"[ \t ‌͏]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    return text, links


def clean_link(url: str) -> str:
    """Short canonical links where possible (LinkedIn tracking URLs are huge)."""
    m = re.search(r"linkedin\.com/(?:comm/)?jobs/view/(\d+)", url)
    if m:
        return f"https://www.linkedin.com/jobs/view/{m.group(1)}/"
    return url


def chunks(text: str, size: int = CHUNK_CHARS):
    lines, buf = text.split("\n"), ""
    for line in lines:
        if len(buf) + len(line) > size and buf:
            yield buf
            buf = ""
        buf += line + "\n"
    if buf.strip():
        yield buf


# ---------------------------------------------------------------- LLM extraction
EXTRACT_PROMPT = """Below is the text of a job alert email. Links are written as [L1], [L2], ...
Extract every job posting in it. Return ONLY JSON in this form:
{"jobs": [{"title": "...", "company": "...", "location": "...",
           "work_mode": "Remote" | "Hybrid" | "On-site" | "", "link": "L3"}]}
Rules:
- "link" is the id of the link that opens that job (usually on the job title).
- Copy title, company and location exactly as written. Do not invent anything.
- Skip ads, newsletters, settings and unsubscribe links.
- If there are no job postings, return {"jobs": []}.

Email subject: {subject}
Email text:
{text}"""


def llm_extract(subject: str, text: str) -> list[dict]:
    prompt = EXTRACT_PROMPT.replace("{subject}", subject).replace("{text}", text)
    r = requests.post(
        f"{rag.OLLAMA_URL}/api/chat",
        json={"model": rag.LLM_MODEL, "stream": False, "format": "json",
              "options": {"temperature": 0, "num_ctx": rag.NUM_CTX},
              "messages": [{"role": "user", "content": prompt}]},
        timeout=600,
    )
    r.raise_for_status()
    try:
        data = json.loads(r.json()["message"]["content"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return []
    jobs = data.get("jobs", []) if isinstance(data, dict) else []
    return [j for j in jobs if isinstance(j, dict) and j.get("title")]


def source_name(sender: str) -> str:
    s = norm(sender)
    for key, name in [("linkedin", "LinkedIn"), ("kariyer", "Kariyer.net"),
                      ("indeed", "Indeed"), ("glassdoor", "Glassdoor"),
                      ("youthall", "Youthall"), ("secretcv", "SecretCV"),
                      ("yenibiris", "Yenibiris")]:
        if key in s:
            return name
    return sender.split("@")[-1].strip("> ") or "Email"


def email_to_jobs(msg) -> list[dict]:
    subject = str(msg.get("subject", ""))
    sender = str(msg.get("from", ""))
    try:
        date = email.utils.parsedate_to_datetime(msg.get("date")).strftime("%Y-%m-%d")
    except Exception:
        date = ""
    source = source_name(sender)
    text, links = email_to_text(msg)

    jobs = []
    for part in chunks(text):
        for j in llm_extract(subject, part):
            m = re.search(r"\d+", str(j.get("link", "")))
            url = clean_link(links[int(m.group()) - 1]) if m and 0 < int(m.group()) <= len(links) else ""
            location = str(j.get("location", "") or "")
            mode = j.get("work_mode") if j.get("work_mode") in ("Remote", "Hybrid", "On-site") else ""
            if not mode:
                loc = norm(location)
                mode = "Remote" if "remote" in loc or "uzaktan" in loc else \
                       "Hybrid" if "hybrid" in loc or "hibrit" in loc else "On-site"
            title = str(j["title"]).strip()
            company = str(j.get("company", "") or "").strip()
            jobs.append({
                "id": "",
                "title": title,
                "company": company or "Unknown",
                "city": find_city(location) or (location or "Unknown"),
                "work_mode": mode,
                "level": guess_level(title),
                "skills": guess_skills(title),
                "description": f"From a {source} job alert ({date}). Location: {location}.",
                "url": url,
                "source": source,
                "date": date,
            })
    return jobs


# ---------------------------------------------------------------- main
def load_json(path: Path, fallback):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def sync(days: int = 14, reset: bool = False, log=print) -> int:
    """Fetch new alert emails and update jobs_mail.json. Returns # of new postings."""
    senders = read_senders()
    if not senders:
        raise SystemExit("mail_senders.txt is empty.")
    seen = set() if reset else set(load_json(SEEN_FILE, []))
    existing = [] if reset else load_json(OUT_FILE, [])
    keys = {(norm(j["title"]), norm(j["company"])) for j in existing}
    urls = {j["url"] for j in existing if j.get("url")}

    imap = gmail_connect()
    try:
        select_all_mail(imap)
        uids = search_alerts(imap, senders, days)
        log(f"Found {len(uids)} alert emails from the last {days} days.")
        new_jobs = []
        for n, uid in enumerate(uids, 1):
            msg = fetch_message(imap, uid)
            if msg is None:
                continue
            msg_id = str(msg.get("message-id", uid.decode()))
            if msg_id in seen:
                continue
            found = email_to_jobs(msg)
            added = 0
            for j in found:
                key = (norm(j["title"]), norm(j["company"]))
                if key in keys or (j["url"] and j["url"] in urls):
                    continue
                keys.add(key)
                if j["url"]:
                    urls.add(j["url"])
                new_jobs.append(j)
                added += 1
            seen.add(msg_id)
            log(f"  [{n}/{len(uids)}] {str(msg.get('subject', ''))[:60]!r}: "
                f"{len(found)} postings, {added} new")
    finally:
        imap.logout()

    all_jobs = existing + new_jobs
    for i, j in enumerate(all_jobs, 1):
        j["id"] = f"M{i}"
    SEEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(all_jobs, ensure_ascii=False, indent=1), encoding="utf-8")
    SEEN_FILE.write_text(json.dumps(sorted(seen)), encoding="utf-8")
    log(f"Saved {len(all_jobs)} postings to {OUT_FILE.name} ({len(new_jobs)} new).")
    return len(new_jobs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14, help="how many days back to read")
    ap.add_argument("--reset", action="store_true", help="re-read all emails from scratch")
    args = ap.parse_args()
    problem = rag.check_ollama()
    if problem:
        raise SystemExit(problem)
    sync(args.days, args.reset)


if __name__ == "__main__":
    main()
