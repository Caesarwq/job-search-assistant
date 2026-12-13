"""
Find new jobs/internships that fit your CV and prepare everything to apply.
This is what the app's "🔄 Find new jobs" button runs.

  1. Read new job alert emails from Gmail (mail_jobs.py)
  2. Keep NEW postings at your target levels and in your field (LLM check)
  3. Rank them against your CV and take the best DAILY_TOP
  4. For each: fit score, missing skills, CV highlights, cover letter;
     postings below MIN_FIT are dropped
  5. If a posting asks you to apply by email: save a Gmail DRAFT with your CV attached
  6. Add them to the tracker (Applications tab)

Nothing is sent and nothing is applied to automatically: you review and apply yourself.

Usage:
  python find_jobs.py            # same as the button
  python find_jobs.py --top 5    # prepare at most 5 postings
Settings (in .env): TARGET_LEVELS, TARGET_FIELD, MIN_FIT, DAILY_TOP, AUTO_DRAFTS.
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np

import applications as A
import rag

SEEN_FILE = rag.CACHE_DIR / "seen_postings.json"
LOG_FILE = rag.DATA_DIR / "find_jobs_log.txt"


def env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


def run(top: int | None = None, use_mail: bool = True, log=print) -> str:
    """Run the pipeline. Returns a short text summary."""
    top = top or int(os.getenv("DAILY_TOP", "8"))
    levels = [l.strip() for l in os.getenv("TARGET_LEVELS", "Intern,Junior").split(",") if l.strip()]

    problem = rag.check_ollama()
    if problem:
        raise SystemExit(problem)
    profile, cv_text = rag.get_profile()
    if not profile:
        raise SystemExit("No CV found. Upload your CV once in the app (Search tab → "
                         "📄 Upload CV) or set CV_PATH in .env.")

    # 1. collect postings from Gmail
    if use_mail:
        try:
            import mail_jobs
            mail_jobs.sync(days=7, log=log)
        except SystemExit as exc:
            log(f"Gmail skipped: {exc}")
        except Exception as exc:
            log(f"Gmail failed: {exc}")
    jobs = rag.load_all(rag.default_data_files())

    tracker = A.load_tracker()
    try:
        seen = set(json.loads(SEEN_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        seen = set()

    # clean up: tracked postings still "New" that are off-field or a poor fit
    pending = [k for k, e in tracker.items() if e["status"] == "New"]
    if pending:
        field_ok = A.check_field([tracker[k]["job"] for k in pending], log=log)
        cleaned = 0
        for k in pending:
            fit = (tracker[k].get("pack") or {}).get("fit_score", 100)
            if not field_ok.get(k, True) or fit < A.MIN_FIT:
                tracker[k]["status"] = "Skipped"
                tracker[k]["notes"] = (tracker[k].get("notes") or "") + \
                    " [auto-skipped: not in your field or low fit]"
                cleaned += 1
        if cleaned:
            log(f"Moved {cleaned} earlier postings that don't fit your field to Skipped.")

    # 2. new postings at your levels and in your field
    new = [j for j in jobs if A.job_key(j) not in seen and A.job_key(j) not in tracker]
    by_level = [j for j in new if not levels or j.get("level") in levels]
    log(f"{len(jobs)} postings, {len(new)} new, {len(by_level)} at levels {', '.join(levels)}.")
    field_ok = A.check_field(by_level, log=log) if by_level else {}
    candidates = [j for j in by_level if field_ok.get(A.job_key(j), True)]
    off_field = len(by_level) - len(candidates)
    log(f"{len(candidates)} in your field, {off_field} skipped (not in your field).")

    # 3. rank against the CV
    picked = []
    if candidates:
        vecs = rag.embed([rag.job_to_text(j) for j in candidates])
        q = rag.embed([rag.profile_to_query(profile)])[0]
        picked = [candidates[i] for i in np.argsort(-(vecs @ q))[:top]]

    # 4-6. application packs, drafts, tracker
    auto_drafts = env_bool("AUTO_DRAFTS", True)
    added = []
    for n, job in enumerate(picked, 1):
        log(f"  [{n}/{len(picked)}] preparing: {job['title']} — {job['company']}")
        try:
            pack = A.make_pack(job, profile, cv_text)
        except Exception as exc:
            log(f"    could not prepare: {exc}")
            continue
        if pack.get("fit_score", 0) < A.MIN_FIT:
            log(f"    skipped: fit {pack.get('fit_score', 0)}/100 is below MIN_FIT={A.MIN_FIT}")
            continue
        key = A.add_job(tracker, job, status="New", pack=pack)
        entry = tracker[key]
        if auto_drafts and pack.get("emails") and pack.get("cover_letter"):
            try:
                A.draft_for(entry, pack["emails"][0], profile)
                log(f"    Gmail draft saved for {pack['emails'][0]}")
            except BaseException as exc:  # SystemExit from missing Gmail setup too
                log(f"    draft not created: {exc}")
        added.append(entry)
        A.save_tracker(tracker)   # save as we go, packs take a while

    seen |= {A.job_key(j) for j in new}
    SEEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    SEEN_FILE.write_text(json.dumps(sorted(seen)), encoding="utf-8")
    A.save_tracker(tracker)

    drafts = sum(1 for e in added if e.get("draft_to"))
    summary = (f"{len(added)} new postings prepared for you ({drafts} Gmail drafts ready). "
               f"{off_field} postings outside your field were ignored.")
    log(summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=None, help="max postings to prepare")
    ap.add_argument("--no-mail", action="store_true", help="don't read Gmail this time")
    args = ap.parse_args()

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as log_f:
        def log(msg):
            print(msg)
            log_f.write(f"{datetime.now():%Y-%m-%d %H:%M} {msg}\n")
            log_f.flush()
        try:
            run(args.top, not args.no_mail, log=log)
        except SystemExit as exc:
            log(f"Stopped: {exc}")
            raise


if __name__ == "__main__":
    main()
