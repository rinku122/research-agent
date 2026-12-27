"""Streamlit UI for the research agent.

Run from inside researchProject:
    streamlit run reserachagentUI.py

pipeline.py is NOT imported on purpose: it calls run_research_pipeline() at
module level (so importing it would start a run) and it returns nothing.
The same steps are replicated here using the building blocks from agent.py.
"""
import time

import streamlit as st

from agent import build_scrap_agent, build_search_agent, writer_chain, critic_chain

st.set_page_config(page_title="Research Agent", page_icon="🔎", layout="wide")

# ---------- styling ----------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    .hero {padding: 1.2rem 1.5rem; border-radius: 14px; margin-bottom: 1rem;
           background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%); color: white;}
    .hero h1 {margin: 0; font-size: 1.9rem; color: white;}
    .hero p {margin: .3rem 0 0 0; opacity: .9;}
    .step {display: flex; gap: .8rem; padding: .75rem .9rem; border-radius: 12px;
           margin-bottom: .55rem; border: 1px solid rgba(128,128,128,.25);}
    .step .icon {font-size: 1.4rem; line-height: 1.6rem;}
    .step .title {font-weight: 600;}
    .step .desc {font-size: .82rem; opacity: .75;}
    .step .tag {font-size: .72rem; margin-left: auto; white-space: nowrap; opacity: .8;}
    .step.pending {opacity: .6;}
    .step.running {border-color: #7c3aed; background: rgba(124,58,237,.10);}
    .step.done {border-color: #16a34a; background: rgba(22,163,74,.08);}
    .step.error {border-color: #dc2626; background: rgba(220,38,38,.08);}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>🔎 Research Agent</h1>'
    "<p>Give a topic — the agent searches the web, reads the best sources, "
    "writes a report and has a critic review it.</p></div>",
    unsafe_allow_html=True,
)

PROMPT_PREFIX = "Search a topic and keep the URLs in the final response, that is very important - "

# ---------- step definitions ----------
STEPS = [
    ("🌐", "Search the web", "Finds relevant sources for your topic"),
    ("🕸️", "Scrape top sources", "Reads up to 2 of the best URLs in depth"),
    ("📝", "Write report", "Combines everything into a structured report"),
    ("🧐", "Critic review", "Reviews the report and gives feedback"),
]
ICONS = {"pending": "⚪", "running": "⏳", "done": "✅", "error": "❌"}
LABELS = {"pending": "Waiting", "running": "In progress...", "done": "Done", "error": "Failed"}


def render_steps(placeholder, statuses, timings=None):
    """Draw the step tracker into the right-hand placeholder."""
    timings = timings or {}
    html = ""
    for i, ((icon, title, desc), status) in enumerate(zip(STEPS, statuses)):
        tag = LABELS[status]
        if status == "done" and i in timings:
            tag = f"Done · {timings[i]:.1f}s"
        html += (
            f'<div class="step {status}"><div class="icon">{ICONS[status]}</div>'
            f'<div><div class="title">{i + 1}. {icon} {title}</div>'
            f'<div class="desc">{desc}</div></div><div class="tag">{tag}</div></div>'
        )
    placeholder.markdown(html, unsafe_allow_html=True)


def run_pipeline(input_topic: str, steps_box) -> dict:
    """Same steps as pipeline.run_research_pipeline, updating the tracker as it goes."""
    state, statuses, timings = {}, ["pending"] * len(STEPS), {}

    def start(i):
        statuses[i] = "running"
        render_steps(steps_box, statuses, timings)
        return time.time()

    def finish(i, t0):
        statuses[i] = "done"
        timings[i] = time.time() - t0
        render_steps(steps_box, statuses, timings)

    current = 0
    try:
        t0 = start(0)
        res = build_search_agent().invoke({"messages": {"role": "user", "content": input_topic}})
        state["search_results"] = res["messages"][-1].content[:-800]
        finish(0, t0)

        current = 1
        t0 = start(1)
        res = build_scrap_agent().invoke({
            "messages": {
                "role": "user",
                "content": (
                    "Giving you some search results, that are curated, but we need more deeper "
                    "analysis , so you can choose top 3 urls from search result given to you and "
                    "scrap those and return the results with there urls in  a good  readable "
                    "format.But keep in mind scrap ATMOST 2, choosing any 2 urls\n "
                    f"{state['search_results']}"
                ),
            }
        })
        state["scrap_results"] = res["messages"][-1].content
        finish(1, t0)

        research_combined = (
            f"SEARCH_RESULT : \n{state['search_results'][:-2500]}\n\n"
            f"DETAILED SCRAPED CONTENT : \n{state['scrap_results'][:-3000]}\n\n"
        )

        current = 2
        t0 = start(2)
        state["report"] = writer_chain.invoke({"topic": input_topic, "research": research_combined})
        finish(2, t0)

        current = 3
        t0 = start(3)
        state["comments"] = critic_chain.invoke({"report": state["report"]})
        finish(3, t0)
    except Exception:
        statuses[current] = "error"
        render_steps(steps_box, statuses, timings)
        raise

    return state


# ---------- layout: left = input + results, right = steps ----------
left, right = st.columns([2.2, 1], gap="large")

with right:
    st.subheader("Pipeline steps")
    steps_box = st.empty()
    render_steps(steps_box, ["pending"] * len(STEPS))
    st.caption("You'll see each step light up here as the agent works.")

with left:
    with st.form("research_form", border=False):
        topic = st.text_input(
            "What do you want to research?",
            placeholder=PROMPT_PREFIX,
        )
        run = st.form_submit_button("🚀 Run research", type="primary", use_container_width=True)

    if run and not topic.strip():
        st.warning("Please enter a topic first.")
    elif run:
        prompt = PROMPT_PREFIX + topic.strip()
        try:
            with st.spinner("Agent is working — this can take a minute or two..."):
                st.session_state["result"] = run_pipeline(prompt, steps_box)
            st.session_state["topic"] = topic.strip()
            st.toast("Research complete!", icon="🎉")
        except Exception as e:
            st.session_state.pop("result", None)
            st.error(f"Pipeline failed: {e}")

    result = st.session_state.get("result")
    if result:
        # keep the tracker showing "all done" when the page reruns (e.g. after a download click)
        if not run:
            render_steps(steps_box, ["done"] * len(STEPS))
        st.subheader(f"Results: {st.session_state.get('topic', '')}")
        tab_report, tab_comments, tab_search, tab_scrap = st.tabs(
            ["📄 Report", "🧐 Critic comments", "🔍 Search results", "🕸️ Scraped content"]
        )
        with tab_report:
            st.markdown(result["report"])
            st.download_button("⬇️ Download report (.md)", str(result["report"]), file_name="report.md")
        with tab_comments:
            st.markdown(result["comments"])
        with tab_search:
            st.markdown(result["search_results"])
        with tab_scrap:
            st.markdown(result["scrap_results"])
    elif not run:
        st.info("Enter a topic above and press **Run research** to get started.")
