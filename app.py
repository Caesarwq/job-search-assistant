"""Gradio UI. Run:  python app.py   ->  http://127.0.0.1:7860"""

import argparse
import html
from pathlib import Path
import inspect

import gradio as gr

import shutil

import applications as A
import rag

CSS = """
.gradio-container { max-width: 900px !important; margin: 0 auto !important; padding: 24px 16px !important; }
footer { display: none !important; }

/* header */
#title h1 { text-align: center; margin: 0 0 4px; font-size: 2em; }
#subtitle p { text-align: center; margin: 0 0 18px; color: var(--body-text-color-subdued); }

/* search panel */
#search-panel { border: 1px solid var(--border-color-primary); border-radius: 14px;
                padding: 16px !important; gap: 12px !important;
                background: var(--background-fill-primary); }
#query textarea { font-size: 1em; }
#actions { gap: 10px !important; flex-wrap: wrap; }
#actions > * { min-width: 160px !important; }
#cv-status { min-height: 0 !important; }
#cv-status p { margin: 0; font-size: 0.9em; color: var(--body-text-color-subdued); }
#examples { margin-top: 2px; }
#run-log textarea { font-family: var(--font-mono); font-size: 0.85em; }

/* results */
#results { margin-top: 20px; gap: 14px !important; }
.section-title h3 { margin: 8px 0 0; }
#answer { border-left: 4px solid var(--color-accent); border-radius: 8px;
          padding: 12px 16px !important; background: var(--background-fill-secondary); }
#answer p:last-child { margin-bottom: 0; }

.job-card { border: 1px solid var(--border-color-primary); border-radius: 12px;
            padding: 14px 16px; margin-bottom: 12px; background: var(--background-fill-primary); }
.job-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }
.job-title { font-weight: 600; font-size: 1.05em; line-height: 1.35; }
.job-id { color: var(--body-text-color-subdued); font-weight: 400; margin-right: 6px; }
.job-score { font-size: 0.85em; font-weight: 600; white-space: nowrap; padding: 2px 10px;
             border-radius: 999px; background: var(--background-fill-secondary); }
.job-meta { color: var(--body-text-color-subdued); font-size: 0.9em; margin: 4px 0 8px; }
.job-desc { font-size: 0.9em; line-height: 1.45; margin: 0 0 8px;
            display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.tag { display: inline-block; padding: 2px 9px; margin: 0 5px 5px 0; border-radius: 999px;
       font-size: 0.8em; background: var(--background-fill-secondary);
       border: 1px solid var(--border-color-primary); }
.job-link { margin-top: 4px; font-size: 0.9em; color: var(--body-text-color-subdued); }
.job-link a { font-weight: 600; text-decoration: none; }
.empty { color: var(--body-text-color-subdued); text-align: center; padding: 24px; }
#prep, #app-detail { border: 1px solid var(--border-color-primary); border-radius: 14px;
                     padding: 16px !important; background: var(--background-fill-primary); }
#apps-toolbar { align-items: end; }
#apps-msg p { margin: 0; font-size: 0.9em; }
#prep-msg p { margin: 0 0 6px; }
#footer-info p { text-align: center; font-size: 0.8em; color: var(--body-text-color-subdued); margin-top: 24px; }

@media (max-width: 640px) {
  .job-head { flex-direction: column; gap: 6px; }
  #actions > * { min-width: 100% !important; }
}
"""

EXAMPLES = [
    "New grad with Java and Spring, looking for a backend job in Istanbul",
    "Junior AI roles where I can work with LLMs and RAG",
    "Remote cybersecurity jobs",
    "Cloud roles that need Kubernetes and AWS",
]


def job_cards(results) -> str:
    def e(s):
        return html.escape(str(s))

    cards = []
    for job, score in results:
        tags = "".join(f'<span class="tag">{e(s)}</span>' for s in job["skills"][:8])
        desc = job.get("description", "").strip().replace("\n", " ")
        desc_html = f'<div class="job-desc">{e(desc[:400])}</div>' if desc else ""
        link = ""
        if job.get("url"):
            src = f" · via {e(job['source'])}" if job.get("source") else ""
            link = (f'<div class="job-link"><a href="{e(job["url"])}" target="_blank">'
                    f'View &amp; apply ↗</a>{src}</div>')
        cards.append(f"""
<div class="job-card">
  <div class="job-head">
    <div class="job-title"><span class="job-id">[{e(job['id'])}]</span>{e(job['title'])}</div>
    <div class="job-score">{score * 100:.0f}% match</div>
  </div>
  <div class="job-meta">{e(job['company'])} · {e(job['city'])} · {e(job['work_mode'])} · {e(job['level'])}</div>
  {desc_html}
  <div>{tags}</div>{link}
</div>""")
    return "".join(cards)


def copyable_textbox(**kw):
    """Textbox with a copy button (the parameter name differs between Gradio versions)."""
    params = inspect.signature(gr.Textbox.__init__).parameters
    if "show_copy_button" in params:
        kw["show_copy_button"] = True
    elif "buttons" in params:
        kw["buttons"] = ["copy"]
    return gr.Textbox(**kw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="*", default=None,
                        help="Job postings file(s) (.json or .csv). Default: your Gmail "
                             "postings in data/. Try the app with: --data sample_jobs.json")
    args = parser.parse_args()

    problem = rag.check_ollama()
    if problem:
        raise SystemExit(problem)

    state = {"results": {}}

    def load_index(paths):
        jobs = rag.load_all(paths) if paths else []
        if not paths:
            print("No postings yet: press 'Find new jobs' in the Applications tab.")
        print(f"Loaded {len(jobs)} postings from {', '.join(Path(p).name for p in paths)}, "
              f"preparing embeddings ({rag.EMBED_MODEL})... the first run can take a moment.")
        state["index"] = rag.JobIndex(jobs)
        state["names"] = ", ".join(Path(p).name for p in paths) or "none yet"
        print("Ready.")

    def info_text():
        cv = rag.cv_path()
        return (f"{len(state['index'].jobs)} postings ({state['names']}) · "
                f"CV: {cv.name if cv else 'not uploaded'} · "
                f"embeddings: {rag.EMBED_MODEL} · LLM: {rag.LLM_MODEL}")

    load_index(args.data or rag.default_data_files())
    show, hide, keep = gr.update(visible=True), gr.update(visible=False), gr.update()

    # ================================================================ search tab
    def run(query, city, work_mode, level, k, my_field):
        if not query.strip():
            yield show, "Type what you are looking for, or upload your CV first.", "", keep
            return
        if not state["index"].jobs:
            yield (show, "There are no postings yet. Go to the **📋 Applications** tab and press "
                   "**🔄 Find new jobs** to collect them from your Gmail job alerts.", "", keep)
            return
        exclude = A.known_off_field() if my_field else None
        results = state["index"].search(query, int(k), city, work_mode, level, exclude)
        if not results:
            yield show, "No jobs match these filters. Try loosening them.", "", keep
            return
        state["results"] = {f"[{j['id']}] {j['title']} — {j['company']}": j for j, _ in results}
        labels = list(state["results"])
        prep = gr.update(choices=labels, value=labels[0])
        cards = job_cards(results)
        answer = ""
        yield show, "_Reading the matches..._", cards, prep
        for chunk in rag.chat_stream(rag.build_messages(query, results)):
            answer += chunk
            yield show, answer, cards, prep

    def read_cv(file):
        if file is None:
            return keep, "", keep
        path = Path(file if isinstance(file, str) else file.name)
        try:
            text = rag.read_pdf(path)
        except Exception as exc:  # broken or encrypted PDF
            return keep, f"⚠️ Could not read this PDF: {exc}", keep
        if len(text) < 50:
            return keep, ("⚠️ No text found in this PDF. If it is a scanned image, "
                          "paste your CV as text instead."), keep
        rag.MY_CV.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, rag.MY_CV)            # remember it for applications
        profile, _ = rag.get_profile(rag.MY_CV)
        if not profile:
            return text[:3000], "⚠️ Could not summarize the CV, so the raw text was used.", info_text()
        name = profile.get("name") or "your CV"
        return rag.profile_to_query(profile), (
            f"✓ Read and saved **{html.escape(name)}**'s CV. Review the summary above, "
            "then press Search."), info_text()

    def prepare_from_search(label):
        job = state["results"].get(label)
        if not job:
            return "Search first, then pick a job.", "", keep
        profile, cv_text = rag.get_profile()
        if not profile:
            return "⚠️ Upload your CV first (📄 Upload CV).", "", keep
        try:
            pack = A.make_pack(job, profile, cv_text)
        except Exception as exc:
            return f"⚠️ Could not prepare: {exc}", "", keep
        tracker = A.load_tracker()
        key = A.add_job(tracker, job, status="Saved", pack=pack)
        A.save_tracker(tracker)
        md = A.pack_markdown(tracker[key]) + "\n\n✓ Saved to the **Applications** tab."
        return md, pack.get("cover_letter", ""), keep

    # ================================================================ applications tab
    FILTERS = ["Active", "All"] + A.STATUSES
    HEADERS = ["Fit", "Status", "Title", "Company", "City", "Applied"]

    def table(filter_by):
        tracker = A.load_tracker()
        items = []
        for key, e in tracker.items():
            if filter_by == "Active" and e["status"] not in A.ACTIVE:
                continue
            if filter_by not in ("Active", "All") and e["status"] != filter_by:
                continue
            items.append((key, e))
        order = {s: i for i, s in enumerate(A.STATUSES)}
        items.sort(key=lambda ke: (order.get(ke[1]["status"], 99),
                                   -((ke[1].get("pack") or {}).get("fit_score", 0))))
        rows = [[(e.get("pack") or {}).get("fit_score", ""), e["status"], e["job"]["title"],
                 e["job"]["company"], e["job"].get("city", ""), e.get("applied", "")]
                for _, e in items]
        counts = {}
        for e in tracker.values():
            counts[e["status"]] = counts.get(e["status"], 0) + 1
        summary = " · ".join(f"{s}: {counts[s]}" for s in A.STATUSES if counts.get(s)) \
            or "Nothing tracked yet. Press 🔄 Find new jobs, or prepare an application from the Search tab."
        return gr.update(value=rows or [[""] * len(HEADERS)]), [k for k, _ in items], summary

    def open_entry(keys, evt: gr.SelectData):
        row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        if row is None or row >= len(keys):
            return None, hide, "", "", "New", "", ""
        key = keys[row]
        e = A.load_tracker().get(key)
        if not e:
            return None, hide, "", "", "New", "", ""
        pack = e.get("pack") or {}
        to = e.get("draft_to") or (pack.get("emails") or [""])[0]
        return (key, show, A.pack_markdown(e), pack.get("cover_letter", ""), e["status"],
                e.get("notes", ""), to)

    def save_entry(key, status, notes, letter, filter_by):
        tracker = A.load_tracker()
        if key not in tracker:
            return "Pick a row first.", *table(filter_by)[:2], keep
        A.set_status(tracker, key, status)
        tracker[key]["notes"] = notes
        if tracker[key].get("pack") is not None:
            tracker[key]["pack"]["cover_letter"] = letter
        A.save_tracker(tracker)
        rows, keys, summary = table(filter_by)
        return f"✓ Saved ({status}).", rows, keys, summary

    def remove_entry(key, filter_by):
        tracker = A.load_tracker()
        if key not in tracker:
            return "Pick a row first.", *table(filter_by), keep
        title = tracker[key]["job"]["title"]
        A.remove(tracker, key)
        A.save_tracker(tracker)
        return f"🗑 Removed “{html.escape(title)}”.", *table(filter_by), hide

    def mark_applied(key, notes, letter, filter_by):
        return save_entry(key, "Applied", notes, letter, filter_by)

    def regenerate(key):
        tracker = A.load_tracker()
        if key not in tracker:
            return "Pick a row first.", keep, keep
        profile, cv_text = rag.get_profile()
        if not profile:
            return "⚠️ Upload your CV first (Search tab → 📄 Upload CV).", keep, keep
        try:
            pack = A.make_pack(tracker[key]["job"], profile, cv_text)
        except Exception as exc:
            return f"⚠️ Could not prepare: {exc}", keep, keep
        tracker[key]["pack"] = pack
        A.save_tracker(tracker)
        return "✓ Application pack ready.", A.pack_markdown(tracker[key]), pack.get("cover_letter", "")

    def make_draft(key, to, letter):
        tracker = A.load_tracker()
        if key not in tracker:
            return "Pick a row first."
        to = (to or "").strip()
        if "@" not in to:
            return "⚠️ Enter the email address the application should go to."
        if not letter.strip():
            return "⚠️ The cover letter is empty. Press **Prepare application** first."
        entry = tracker[key]
        if not entry.get("pack"):
            entry["pack"] = {}
        entry["pack"]["cover_letter"] = letter
        try:
            A.draft_for(entry, to, rag.get_profile()[0])
        except BaseException as exc:   # SystemExit from Gmail setup problems too
            return f"⚠️ Draft not created: {exc}"
        A.save_tracker(tracker)
        cv = rag.cv_path()
        return (f"✓ Draft saved in Gmail → {html.escape(to)}"
                + (f" with {cv.name} attached" if cv else " (no CV attached: upload your CV)")
                + ". Review it in Gmail and press Send yourself.")

    def make_alert_links(extra, location):
        profile, _ = rag.get_profile()
        return A.alert_links_markdown(A.alert_searches(profile, extra), location.strip())

    def find_new_jobs(filter_by):
        """Run the whole pipeline in a thread and stream its log to the page."""
        import threading
        import time
        import find_jobs

        logs, result = [], {}

        def work():
            try:
                result["summary"] = find_jobs.run(log=logs.append)
            except BaseException as exc:   # SystemExit carries readable setup messages
                result["error"] = str(exc)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        while thread.is_alive():
            yield ("_Working… reading your Gmail job alerts and preparing applications. "
                   "This takes a few minutes._", gr.update(value="\n".join(logs[-14:]), visible=True),
                   *([keep] * 7))
            time.sleep(1)

        load_index(rag.default_data_files())
        idx = state["index"]
        rows, keys, summary = table(filter_by)
        if "error" in result:
            msg = f"⚠️ {result['error']}"
        else:
            text = result.get("summary", "")
            msg = "✓ Done. " + text
            if text and not text.startswith("0 "):
                msg += " They are in the table below with status **New**."
        yield (msg, gr.update(value="\n".join(logs[-14:]), visible=True), rows, keys, summary,
               gr.update(choices=idx.options("city"), value=rag.ALL),
               gr.update(choices=idx.options("work_mode"), value=rag.ALL),
               gr.update(choices=idx.options("level"), value=rag.ALL),
               info_text())

    # Gradio 6 takes theme/css in launch(), older versions in Blocks()
    style = {"theme": gr.themes.Soft(), "css": CSS}
    new_api = "css" not in inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs = {} if new_api else style
    launch_kwargs = style if new_api else {}

    with gr.Blocks(title="Job Search (RAG)", **blocks_kwargs) as demo:
        gr.Markdown("# 🔎 Job Search", elem_id="title")
        gr.Markdown("Find jobs and internships that fit your CV and prepare your applications. "
                    "Everything runs locally on your computer.", elem_id="subtitle")

        with gr.Tabs():
            # ------------------------------------------------ Search
            with gr.Tab("🔎 Search"):
                with gr.Column(elem_id="search-panel"):
                    query = gr.Textbox(
                        show_label=False, lines=4, max_lines=12, elem_id="query",
                        placeholder="e.g. Software engineering internship in Istanbul, "
                                    "or upload your CV")
                    with gr.Row(elem_id="actions"):
                        cv_btn = gr.UploadButton("📄 Upload CV (PDF)", file_types=[".pdf"],
                                                 type="filepath", variant="secondary", scale=1)
                        btn = gr.Button("🔎 Search", variant="primary", scale=2)
                    cv_status = gr.Markdown(elem_id="cv-status")

                    with gr.Accordion("Filters", open=False):
                        with gr.Row():
                            city = gr.Dropdown(state["index"].options("city"), value=rag.ALL,
                                               label="City")
                            work_mode = gr.Dropdown(state["index"].options("work_mode"),
                                                    value=rag.ALL, label="Work mode")
                            level = gr.Dropdown(state["index"].options("level"), value=rag.ALL,
                                                label="Level")
                        with gr.Row():
                            k = gr.Slider(1, 10, value=5, step=1, label="Number of jobs", scale=3)
                            my_field = gr.Checkbox(value=True, scale=1,
                                                   label="Only jobs in my field")

                with gr.Column(elem_id="examples"):
                    gr.Examples(EXAMPLES, inputs=query, label="Try an example")

                with gr.Column(visible=False, elem_id="results") as results_box:
                    gr.Markdown("### 💡 Recommendation", elem_classes="section-title")
                    answer = gr.Markdown(elem_id="answer")
                    gr.Markdown("### 📋 Matching jobs", elem_classes="section-title")
                    cards = gr.HTML()

                    gr.Markdown("### ✍️ Prepare an application", elem_classes="section-title")
                    with gr.Column(elem_id="prep"):
                        with gr.Row(equal_height=True):
                            prep_dd = gr.Dropdown([], label="Job", scale=4)
                            prep_btn = gr.Button("Prepare application", variant="primary", scale=1)
                        prep_out = gr.Markdown(elem_id="prep-msg")
                        prep_letter = copyable_textbox(label="Cover letter (edit freely)",
                                                       lines=10, max_lines=30)

            # ------------------------------------------------ Applications
            with gr.Tab("📋 Applications"):
                with gr.Row(elem_id="apps-toolbar"):
                    flt = gr.Dropdown(FILTERS, value="Active", label="Show", scale=2)
                    refresh_btn = gr.Button("↻ Refresh", scale=1)
                    find_btn = gr.Button("🔄 Find new jobs", variant="primary", scale=2)
                apps_msg = gr.Markdown(
                    "Press **Find new jobs** to read your Gmail job alerts (LinkedIn, Kariyer.net, ...), "
                    "keep the postings in your field and prepare applications for the best ones.",
                    elem_id="apps-msg")
                run_log = gr.Textbox(label="Progress", lines=8, max_lines=14, visible=False,
                                     interactive=False, elem_id="run-log")
                apps_summary = gr.Markdown()
                df_kwargs = {}
                if "column_widths" in inspect.signature(gr.Dataframe.__init__).parameters:
                    df_kwargs["column_widths"] = ["7%", "11%", "36%", "22%", "12%", "12%"]
                apps_table = gr.Dataframe(headers=HEADERS, interactive=False, wrap=True,
                                          **df_kwargs)
                row_keys = gr.State([])
                current = gr.State(None)

                with gr.Accordion("🔔 Set up job alerts on LinkedIn / Kariyer.net", open=False):
                    gr.Markdown("Job alert emails are where your postings come from. Make a "
                                "list of searches from your CV, then turn each one into an "
                                "alert with one click on the site.")
                    with gr.Row():
                        alert_extra = gr.Textbox(label="Extra searches (one per line, optional)",
                                                 lines=3, scale=3,
                                                 placeholder="e.g. yazılım stajyer\nJunior Cyber Security")
                        with gr.Column(scale=1):
                            alert_loc = gr.Textbox(label="Location (LinkedIn)", value="Istanbul, Türkiye")
                            alert_btn = gr.Button("Make alert links", variant="secondary")
                    alert_out = gr.Markdown()

                with gr.Column(visible=False, elem_id="app-detail") as detail:
                    detail_md = gr.Markdown()
                    letter = copyable_textbox(label="Cover letter (edit freely)", lines=10,
                                              max_lines=30)
                    with gr.Row():
                        status_dd = gr.Dropdown(A.STATUSES, label="Status", scale=1)
                        notes = gr.Textbox(label="Notes", lines=1, scale=3)
                    with gr.Row():
                        save_btn = gr.Button("💾 Save", scale=1)
                        applied_btn = gr.Button("✅ Mark as applied", variant="primary", scale=1)
                        regen_btn = gr.Button("✍️ Prepare application", scale=1)
                        remove_btn = gr.Button("🗑 Remove", variant="stop", scale=1)
                    with gr.Row(equal_height=True):
                        draft_to = gr.Textbox(label="Apply by email: send to", scale=3,
                                              placeholder="hr@company.com")
                        draft_btn = gr.Button("✉ Create Gmail draft", scale=1)
                    detail_msg = gr.Markdown()

        footer = gr.Markdown(info_text(), elem_id="footer-info")

        # ---- events: search
        cv_btn.upload(lambda: "_Reading your CV…_", None, cv_status).then(
            read_cv, cv_btn, [query, cv_status, footer])
        inputs = [query, city, work_mode, level, k, my_field]
        outputs = [results_box, answer, cards, prep_dd]
        btn.click(run, inputs, outputs)
        query.submit(run, inputs, outputs)
        prep_btn.click(lambda: ("_Preparing… this takes a little while._", ""), None,
                       [prep_out, prep_letter]).then(
            prepare_from_search, prep_dd, [prep_out, prep_letter, footer])

        # ---- events: applications
        table_out = [apps_table, row_keys, apps_summary]
        demo.load(table, flt, table_out)
        flt.change(table, flt, table_out)
        refresh_btn.click(table, flt, table_out)
        apps_table.select(open_entry, row_keys,
                          [current, detail, detail_md, letter, status_dd, notes, draft_to])
        save_btn.click(save_entry, [current, status_dd, notes, letter, flt],
                       [detail_msg] + table_out)
        applied_btn.click(mark_applied, [current, notes, letter, flt],
                          [detail_msg] + table_out).then(lambda: "Applied", None, status_dd)
        regen_btn.click(lambda: "_Preparing… this takes a little while._", None, detail_msg).then(
            regenerate, current, [detail_msg, detail_md, letter])
        remove_btn.click(remove_entry, [current, flt], [apps_msg] + table_out + [detail])
        draft_btn.click(make_draft, [current, draft_to, letter], detail_msg)
        alert_btn.click(make_alert_links, [alert_extra, alert_loc], alert_out)
        find_btn.click(find_new_jobs, flt, [apps_msg, run_log] + table_out
                        + [city, work_mode, level, footer])

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
