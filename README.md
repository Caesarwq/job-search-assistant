# 🔎 Job Search Assistant (local RAG)

A local AI assistant that finds jobs and internships that fit your CV and prepares your applications.
It reads the job alert emails that LinkedIn, Kariyer.net, Indeed and others send to your Gmail,
keeps only the postings in your field, ranks them against your CV and writes a tailored cover
letter for each one. **You stay in control: it never sends an email or submits an application.**

Everything runs on your own computer with [Ollama](https://ollama.com): your CV and emails never leave your machine.

## Features

- **Search in plain language or with your CV** — upload a PDF CV; the LLM turns it into a profile
  (target roles, level, skills) and searches the postings semantically (RAG over local embeddings).
- **Postings from your Gmail job alerts** — alert emails are parsed by the LLM into structured postings
  with a direct link to the original posting on LinkedIn / Kariyer.net, where you apply.
- **Field and fit filters** — the LLM drops postings outside your field (e.g. couriers, sales) and
  postings whose fit score is too low.
- **Application pack for every match** — fit score (0–100), why it fits, missing skills,
  what to highlight from your CV, and a cover letter in the posting's language.
- **Gmail drafts** — when a posting says "send your CV to …@…", a draft with the cover letter and your
  CV attached is saved in Gmail. You review it and press *Send* yourself.
- **Application tracker** — New → Saved → Applied → Interview → Offer / Rejected, with notes and dates.
- **Job alert helper** — builds LinkedIn and Kariyer.net search links from your CV so you can turn them
  into alerts with one click.

## How it works

```
Gmail job alerts ──► LLM extracts postings ──► data/jobs_mail.json
                                                     │
CV (PDF) ──► LLM profile ──► embeddings (bge-m3) ──► cosine similarity ──► top matches
                                                     │
              level filter ──► field check (LLM) ──► application pack (LLM: fit, letter)
                                                     │
                                  tracker (Applications tab) + Gmail drafts
```

| Part | Tool |
|---|---|
| LLM | `qwen2.5:7b` via Ollama |
| Embeddings | `bge-m3` via Ollama (works well for Turkish and English) |
| UI | Gradio |
| Email | Gmail over IMAP (read-only for alerts; drafts only) |
| PDF | pypdf |

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/download)
- About 6 GB free disk space for the models; a GPU is recommended for `qwen2.5:7b`
  (on a weaker machine use `qwen2.5:3b`, see *Configuration*)
- A Gmail account with 2-Step Verification (for job alerts)

## Installation

```bash
git clone https://github.com/Caesarwq/job-search-assistant.git
cd job-search-assistant

# models (once)
ollama pull bge-m3
ollama pull qwen2.5:7b

# Python packages
pip install -r requirements.txt
```

### Gmail setup

1. Turn on **2-Step Verification** in your Google account.
2. Create an **App Password** at <https://myaccount.google.com/apppasswords>.
3. Copy `.env.example` to `.env` and fill in your Gmail address and the 16-character App Password.
   `.env` is in `.gitignore`, so it is never committed.

### Job alerts

Turn on job alerts on the sites you use, for example on LinkedIn (run a search → *Get job alerts for
this search*) and Kariyer.net (*İş Alarmı Kur*). The app's **🔔 Set up job alerts** section builds the
search links for you from your CV.

## Usage

```bash
python app.py          # or double-click start_app.bat on Windows
```

Open <http://127.0.0.1:7860>.

1. **Search tab → 📄 Upload CV (PDF).** Your CV is read, summarized and saved to `data/my_cv.pdf`.
2. **Applications tab → 🔄 Find new jobs.** Reads new alert emails, filters by level and field,
   ranks the postings against your CV and prepares an application pack for the best ones.
   Progress is shown live.
3. **Click a row** to read the pack, edit and copy the cover letter, create a Gmail draft,
   change the status or add notes. Open the posting link and apply on the site.
4. **Search tab** lets you search all postings in your own words and prepare an application
   for any result.

From a terminal: `python find_jobs.py` (same as the button) or `python mail_jobs.py --days 30`
(only read Gmail).

**Try it without Gmail:** `python app.py --data sample_jobs.json` loads 30 fictional sample postings.

## Configuration

All settings go in `.env` (see `.env.example`):

| Setting | Default | Meaning |
|---|---|---|
| `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD` | — | Gmail account for alerts and drafts |
| `TARGET_LEVELS` | `Intern,Junior` | Levels to keep (`Intern`, `Junior`, `Mid`, `Senior`) |
| `TARGET_FIELD` | computer engineering roles | Description of your field for the LLM field check |
| `MIN_FIT` | `50` | Minimum fit score (0–100) to keep a posting |
| `DAILY_TOP` | `8` | How many postings to prepare per run |
| `AUTO_DRAFTS` | `1` | Save Gmail drafts for apply-by-email postings |
| `CV_PATH` | `data/my_cv.pdf` | Use a CV from another location |
| `LLM_MODEL` / `EMBED_MODEL` | `qwen2.5:7b` / `bge-m3` | Ollama models |

Which senders count as job alerts is set in `mail_senders.txt` (one address or domain per line).

## Project structure

```
app.py             Gradio interface (Search and Applications tabs)
rag.py             Ollama embeddings/chat, vector search, CV reading and profile
mail_jobs.py       Gmail job alert emails → postings (data/jobs_mail.json)
find_jobs.py       "Find new jobs": filter → rank → application packs → drafts → tracker
applications.py    Tracker, field check, application packs, Gmail drafts, alert links
mail_senders.txt   Senders treated as job alerts
sample_jobs.json   30 fictional postings for trying the app
.env.example       Settings template
start_app.bat      Windows launcher
data/              Your data, created at runtime and never committed:
                   my_cv.pdf, jobs_mail.json, tracker.json, cache/
```

## Privacy and limits

- Everything runs locally. The only things written to Gmail are drafts you asked for; nothing is sent.
- Alert emails are opened read-only (nothing is deleted, moved or marked as read).
- The app does not scrape LinkedIn or Kariyer.net and does not apply anywhere automatically.
- Alert emails usually contain only title, company and location, so matching uses that information.
  Open the posting to read the full description before you apply.
- Cover letters use only facts from your CV, but always read and adjust them before sending.
- Levels and skills of postings are guessed from their titles with simple rules.
