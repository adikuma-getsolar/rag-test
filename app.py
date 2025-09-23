import os
import json
import time
import requests
import streamlit as st
from db import init_schema, insert_feedback, fetch_metrics

# config
RAG_API_BASE = os.getenv("RAG_API_BASE", "").rstrip("/")
X_API_KEY = os.getenv("X_API_KEY", "")

# initialize database
init_schema()

# page setup
st.set_page_config(
    page_title="RAG Reviewer", layout="centered", initial_sidebar_state="collapsed"
)

# custom css for clean look
st.markdown(
    """
    <style>
    .stApp {
        max-width: 800px;
        margin: 0 auto;
    }
    /* fix expander colors for dark theme compatibility */
    div[data-testid="stExpander"] {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 6px;
        margin-bottom: 8px;
    }
    div[data-testid="stExpander"] div[data-testid="stExpanderContent"] {
        color: inherit;
    }
    div[data-testid="stExpander"] p {
        color: inherit;
    }
    .score-badge {
        background: #0969da;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8em;
        font-weight: 500;
        margin-left: 8px;
    }
    .metric-container {
        background: rgba(255, 255, 255, 0.05);
        padding: 12px;
        border-radius: 6px;
        margin: 16px 0;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# header
st.title("🔍 RAG Reviewer")
st.caption("evaluate retrieval quality by labeling search results")

# check api config
if not RAG_API_BASE:
    st.error("⚠️ RAG_API_BASE not configured")
    st.stop()

# session state
if "pending_feedback" not in st.session_state:
    st.session_state.pending_feedback = None
if "last_results" not in st.session_state:
    st.session_state.last_results = None

# metrics bar
metrics = fetch_metrics()
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total", metrics["total"])
with col2:
    st.metric("Relevant", metrics["positives"], delta_color="normal")
with col3:
    st.metric("Not Relevant", metrics["negatives"], delta_color="inverse")
with col4:
    accuracy_pct = metrics["accuracy"] * 100
    st.metric("Accuracy", f"{accuracy_pct:.1f}%")

st.divider()

# search interface
with st.container():
    # question input
    question = st.text_area(
        "Question",
        placeholder="Enter your search query...",
        height=80,
        key="question_input",
    )

    # parameters in columns
    col1, col2, col3 = st.columns([1, 1, 2])

    with col1:
        k = st.number_input(
            "Results (k)",
            min_value=1,
            max_value=50,
            value=5,
            step=1,
            help="Number of results to retrieve",
        )

    with col2:
        alpha = st.slider(
            "Alpha",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Hybrid search weight (0=dense, 1=sparse)",
        )

    with col3:
        # search button
        search_disabled = st.session_state.pending_feedback is not None
        if st.button(
            "🔍 Search",
            use_container_width=True,
            disabled=search_disabled,
            type="primary",
        ):
            if not question.strip():
                st.warning("Please enter a question")
            else:
                # prepare request
                payload = {
                    "query": question.strip(),
                    "mode": "hybrid",
                    "k": k,
                    "alpha": alpha,
                    "ef_search": 100,
                    "filters": None,
                }

                # make api call
                try:
                    start_time = time.time()
                    headers = {"x-api-key": X_API_KEY} if X_API_KEY else {}
                    response = requests.post(
                        f"{RAG_API_BASE}/rag/search",
                        json=payload,
                        headers=headers,
                        timeout=30,
                    )
                    response.raise_for_status()

                    data = response.json()
                    hits = data.get("hits", [])
                    elapsed_ms = (time.time() - start_time) * 1000

                    # store for feedback
                    st.session_state.pending_feedback = {
                        "question": question.strip(),
                        "payload": payload,
                        "hits": hits,
                    }
                    st.session_state.last_results = hits

                    # success message (full width)
                    with st.container():
                        st.success(f"✓ Found {len(hits)} results in {elapsed_ms:.0f}ms")

                except Exception as e:
                    st.error(f"Search failed: {str(e)}")

# show pending feedback warning
if st.session_state.pending_feedback:
    st.info("👆 Please label the results below before running a new search")

# display results
if st.session_state.last_results:
    st.subheader("Search Results")

    # results as expandable items
    for i, hit in enumerate(st.session_state.last_results, 1):
        # extract data with better fallbacks
        title = hit.get("title", "")
        if not title or title == "":
            # fallback to url or meta file name
            title = hit.get("url", "")
            if not title:
                meta = hit.get("meta", {})
                title = meta.get("file", "Untitled")

        # clean up title if it's too long
        if len(title) > 100:
            title = title[:97] + "..."

        score = hit.get("score", 0)
        content = hit.get("content", "No content available")
        url = hit.get("url", "")
        meta = hit.get("meta", {})

        # format score for display
        if isinstance(score, (int, float)):
            score_display = f"Score: {score:.3f}"
        else:
            score_display = "Score: -"

        # create expander with title and score
        header_text = f"{i}. {title} • {score_display}"

        # expandable result
        with st.expander(header_text):
            # metadata pills
            if meta:
                pills = []
                if meta.get("category"):
                    pills.append(f"📁 {meta['category']}")
                if meta.get("country"):
                    pills.append(f"🌍 {meta['country']}")
                if pills:
                    st.caption(" • ".join(pills))

            # content preview (limit to 500 chars)
            if len(content) > 500:
                st.write(content[:500] + "...")
            else:
                st.write(content)

            # link if available
            if url:
                st.link_button("🔗 View Source", url, use_container_width=False)

    # feedback buttons
    st.divider()

    if st.session_state.pending_feedback:
        st.subheader("Is this result set relevant?")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("✅ Relevant", use_container_width=True, type="primary"):
                try:
                    # save positive feedback
                    feedback = st.session_state.pending_feedback
                    insert_feedback(
                        user_id=None,
                        question=feedback["question"],
                        params_json=json.dumps(feedback["payload"]),
                        hits_json=json.dumps(feedback["hits"]),
                        label="positive",
                    )
                    st.session_state.pending_feedback = None
                    st.success("✓ Marked as relevant")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to save: {str(e)}")

        with col2:
            if st.button("❌ Not Relevant", use_container_width=True):
                try:
                    # save negative feedback
                    feedback = st.session_state.pending_feedback
                    insert_feedback(
                        user_id=None,
                        question=feedback["question"],
                        params_json=json.dumps(feedback["payload"]),
                        hits_json=json.dumps(feedback["hits"]),
                        label="negative",
                    )
                    st.session_state.pending_feedback = None
                    st.warning("✓ Marked as not relevant")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to save: {str(e)}")

# footer
st.divider()
st.caption("RAG Reviewer • Evaluate search quality one query at a time")
