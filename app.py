import uuid
from dataclasses import replace
import streamlit as st
from agent import save_approved_items
from graph_agent_fast import extract_with_review_fast as extract_action_items

st.set_page_config(page_title="Meeting Action-Item Agent", page_icon="✅", layout="centered")

st.title("✅ Meeting Action-Item Agent")
st.caption(
    "Paste a meeting transcript. The agent extracts action items (owner, task, "
    "deadline, confidence). Nothing is saved until you review and approve each item — "
    "the agent proposes, you decide."
)

if "result" not in st.session_state:
    st.session_state.result = None
if "approved_count" not in st.session_state:
    st.session_state.approved_count = 0

with st.expander("Try a sample transcript"):
    sample = (
        "Priya: Okay, let's wrap up. Raj, can you send the revised pricing deck "
        "by Thursday?\n"
        "Raj: Sure, Thursday works.\n"
        "Priya: Great. Also, someone should really look into the churn numbers "
        "at some point.\n"
        "Meera: I'll take the churn analysis, I can have a first pass by next Friday.\n"
        "Priya: Perfect. And I'll follow up with legal on the contract redlines "
        "this week.\n"
    )
    st.code(sample)
    if st.button("Use this sample"):
        st.session_state.transcript_input = sample

transcript = st.text_area(
    "Transcript",
    key="transcript_input",
    height=220,
    placeholder="Paste transcript text here...",
)

col1, col2 = st.columns([1, 3])
with col1:
    run_clicked = st.button("Extract action items", type="primary")

if run_clicked:
    if not transcript.strip():
        st.warning("Paste a transcript first.")
    else:
        with st.spinner("Extracting..."):
            st.session_state.result = extract_action_items(transcript)
            st.session_state.approved_count = 0
            # new widget keys, so ticks from an earlier run never carry over
            st.session_state.run_id = uuid.uuid4().hex

result = st.session_state.result

if result is not None:
    if not result.success:
        st.error(f"Extraction failed: {result.error}")
        if result.raw_response:
            with st.expander("Raw model output (for debugging)"):
                st.code(result.raw_response)
    else:
        st.success(
            f"Found {len(result.action_items)} candidate action item(s) "
            f"in {result.latency_seconds:.1f}s "
            f"({result.input_tokens} in / {result.output_tokens} out tokens)."
        )

        if result.unclear_mentions:
            with st.expander(f"⚠️ {len(result.unclear_mentions)} vague mention(s) not extracted"):
                for m in result.unclear_mentions:
                    st.write(f"- {m}")

        st.subheader("Review before approving")
        run_id = st.session_state.run_id
        if st.checkbox("Demo: simulate reviewer failure", key=f"sim_{run_id}"):
            result = replace(result, review_status="not_reviewed")
        can_save = True
        if result.review_status == "not_reviewed":
            st.warning("⚠️ NOT REVIEWED: the reviewer failed. Check every item against the transcript.")
            can_save = st.checkbox("I understand these items were not reviewed", key=f"ack_{run_id}")
        elif result.review_status == "flagged":
            st.warning("The reviewer still has concerns:\n\n" + "\n".join(f"- {i}" for i in result.review_issues))

        approved_items = []
        for i, item in enumerate(result.action_items):
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.markdown(f"**{item['task']}**")
                    st.caption(
                        f"Owner: {item.get('owner') or '— not stated —'} | "
                        f"Deadline: {item.get('deadline') or '— not stated —'} | "
                        f"Confidence: {item.get('confidence', 0):.2f}"
                    )
                with c2:
                    approve = st.checkbox("Approve", key=f"approve_{run_id}_{i}")
                if approve:
                    approved_items.append(item)

        if st.button(f"Save {len(approved_items)} approved item(s)", disabled=not can_save or len(approved_items) == 0):
            n = save_approved_items(
                [{**item, "review_status": result.review_status} for item in approved_items]
            )
            st.session_state.approved_count += n
            st.success(f"Saved {n} approved item(s) to the task log.")

if st.session_state.approved_count:
    st.info(f"Total approved this session: {st.session_state.approved_count}")

st.divider()
st.caption(
    "A small, single-purpose agent: an extractor, a rule-based grounding check, and an "
    "independent LLM reviewer that only runs on suspicious inputs, built as a LangGraph "
    "workflow. A validated schema and a hard human-approval gate come before anything "
    "persists. See eval_runner.py for the evaluation harness and agent_runs.log for run traces."
)
