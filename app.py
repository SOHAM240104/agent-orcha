import streamlit as st

from main import run_orchestrator


st.set_page_config(page_title="Multi-Agent Orchestrator Demo", layout="wide")
st.title("Experimental Multi-Agent Orchestrator")
st.caption("LLM Router -> Selected Agents -> First Agent Output")

query = st.text_input("Ask a question")
run = st.button("Run")

if run and query.strip():
    with st.spinner("Running orchestrator..."):
        final_answer, trace = run_orchestrator(query.strip())

    routing = trace.steps["routing"].data
    if routing.get("needs_clarification"):
        st.warning(f"Router follow-up: {routing.get('follow_up_question', '')}")

    st.subheader("Final Answer")
    st.write(final_answer)
    supporting_sources = trace.steps["selection"].data.get("supporting_sources", [])
    st.caption("Supporting sources from selected primary agent")
    st.json(supporting_sources)

    st.metric("Primary Agent", trace.winner or "unknown")

    st.subheader("Agent Answers")
    outputs = trace.steps["agent_outputs"].data
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        st.caption("RAG")
        st.write(outputs.get("rag", {}).get("answer", ""))
    with a2:
        st.caption("Web")
        st.write(outputs.get("web", {}).get("answer", ""))
    with a3:
        st.caption("Logic")
        st.write(outputs.get("logic", {}).get("answer", ""))
    with a4:
        st.caption("Crawl")
        st.write(outputs.get("crawl", {}).get("answer", ""))

    st.subheader("Orchestrator Thinking")
    with st.expander("Routing Decision", expanded=True):
        st.json(trace.steps["routing"].data)

    with st.expander("Agent Outputs", expanded=False):
        st.json(trace.steps["agent_outputs"].data)

    with st.expander("Selection", expanded=True):
        st.json(trace.steps["selection"].data)

