"""Connect graph nodes, define edges and compile with memory."""
from schemas import State
from nodes import (
    original_query, rewritten_query, retrieve_documents,
    evaluate_and_generate, retry_retrieval, log_knowledge_gap,
    final_response, check_condition, check_evidence,
)
from session_manager import memory

from langgraph.graph import StateGraph, START, END

workflow = StateGraph(State)
workflow.add_node("original_query", original_query)
workflow.add_node("rewrite_query", rewritten_query)
workflow.add_node("retrieve_documents", retrieve_documents)
workflow.add_node("evaluate_and_generate", evaluate_and_generate)
workflow.add_node("retry_retrieval", retry_retrieval)
workflow.add_node("log_knowledge_gap", log_knowledge_gap)
workflow.add_node("final_response", final_response)

#edges
workflow.add_conditional_edges(START,check_condition,{
        "no_history": "original_query",
        "history_exists": "rewrite_query"
    })
workflow.add_edge("original_query", "retrieve_documents")
workflow.add_edge("rewrite_query", "retrieve_documents")
workflow.add_edge("retrieve_documents", "evaluate_and_generate")
workflow.add_conditional_edges("evaluate_and_generate",check_evidence,
    {
        "sufficient_or_out_of_scope": "final_response",
        "partial_or_insufficient": "retry_retrieval",
         "retry_exhausted": "log_knowledge_gap",
        "conflicting": "log_knowledge_gap"
    })
workflow.add_edge("retry_retrieval", "evaluate_and_generate")
workflow.add_edge("log_knowledge_gap", "final_response")
workflow.add_edge("final_response", END)

graph = workflow.compile(checkpointer=memory)
