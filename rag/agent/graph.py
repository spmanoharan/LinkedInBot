"""
agent/graph.py
LangGraph orchestration graph - Point 14.

START -> parse_job_description -> retrieve_documents -> tailor_resume
      -> generate_cover_letter -> validate_output -> submit_application -> END

Conditional edges:
  retrieve_documents -> fallback_retrieve  (if empty)
  validate_output    -> tailor_resume      (FAIL, < max retries)
  validate_output    -> submit_application (PASS or max retries)
"""
from langgraph.graph import StateGraph, END

from agent.state import JobApplicationState
from agent.nodes import (
    MAX_VALIDATION_ATTEMPTS,
    parse_job_description,
    retrieve_documents,
    tailor_resume,
    generate_cover_letter,
    validate_output,
    submit_application,
    fallback_retrieve,
)


def _route_retrieval(state: JobApplicationState) -> str:
    if not state.get("resume_chunks"):
        print("[Router] Empty retrieval -> fallback_retrieve")
        return "fallback_retrieve"
    return "tailor_resume"


def _route_validation(state: JobApplicationState) -> str:
    passed   = state.get("validation_result", {}).get("status") == "PASS"
    attempts = state.get("validation_attempts", 0)
    if passed:
        print("[Router] PASS -> submit_application")
        return "submit_application"
    if attempts < MAX_VALIDATION_ATTEMPTS:
        print(f"[Router] FAIL (attempt {attempts}) -> regenerate")
        return "tailor_resume"
    print(f"[Router] Max retries reached -> submit anyway")
    return "submit_application"


def build_graph():
    g = StateGraph(JobApplicationState)

    g.add_node("parse_job_description", parse_job_description)
    g.add_node("retrieve_documents",    retrieve_documents)
    g.add_node("fallback_retrieve",     fallback_retrieve)
    g.add_node("tailor_resume",         tailor_resume)
    g.add_node("generate_cover_letter", generate_cover_letter)
    g.add_node("validate_output",       validate_output)
    g.add_node("submit_application",    submit_application)

    g.set_entry_point("parse_job_description")

    g.add_edge("parse_job_description", "retrieve_documents")
    g.add_edge("fallback_retrieve",     "tailor_resume")
    g.add_edge("tailor_resume",         "generate_cover_letter")
    g.add_edge("generate_cover_letter", "validate_output")
    g.add_edge("submit_application",    END)

    g.add_conditional_edges(
        "retrieve_documents", _route_retrieval,
        {"fallback_retrieve": "fallback_retrieve", "tailor_resume": "tailor_resume"},
    )
    g.add_conditional_edges(
        "validate_output", _route_validation,
        {"tailor_resume": "tailor_resume", "submit_application": "submit_application"},
    )

    return g.compile()


def get_compiled_graph():
    return build_graph()
