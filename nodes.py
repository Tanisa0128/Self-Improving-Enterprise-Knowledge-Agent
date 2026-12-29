"""LangGraph nodes and conditional routing functions."""
from langchain_core.messages import AIMessage

from config import RETRY_K
from schemas import State
from models import llm, structured_llm
from prompts import rewrite_prompt, prompt
from knowledge_base import vector_store, retriever
from database import save_knowledge_gap

def check_condition(state:State):
    if len(state['messages'])>1:
        return 'history_exists'
    else:
        return 'no_history'

def original_query(state:State):
    return{
        'query_rewrite':state['query']
    }

def rewritten_query(state:State):
    prompting= rewrite_prompt.invoke({
        "chat_history":state["messages"][:-1][-6:],
        "query":state["query"]
    }
    )
    response=llm.invoke(prompting)

    return {
        "query_rewrite": response.content
    }

def retrieve_documents(state:State):
    docs=retriever.invoke(state['query_rewrite'])
    return{
        "documents":docs
    }

def evaluate_and_generate(state: State):

    context = "\n\n".join(
        f"content: {d.page_content}\n"
        f"source: {d.metadata['source']}\n"
        f"page: {d.metadata['page'] + 1}"
        for d in state["documents"]
    )

    prompting = prompt.invoke({
        "context": context,
        "query": state["query_rewrite"]
    })

    response = structured_llm.invoke(prompting)
    

    return {
        "evidence": response
    }

def check_evidence(state: State):
    status = state["evidence"].Status.strip().lower()

    if status in ("sufficient", "out_of_scope"):
        return "sufficient_or_out_of_scope"

    elif status in ("partial", "insufficient"):
        if state["retry_count"] >= 1:
            return "retry_exhausted"
        else:
            return "partial_or_insufficient"

    elif status == "conflicting":
        return "conflicting"

    raise ValueError(f"Unexpected evidence status: {status}")

def retry_retrieval(state:State):
    retrive=vector_store.as_retriever(search_kwargs={"k": RETRY_K})
    docs=retrive.invoke(state["query_rewrite"])
    return{
        "documents" : docs,
        "retry_count": state["retry_count"] + 1
    }

def final_response(state:State):
     answer = state["evidence"].Answer
     return{
        "messages": [AIMessage(content=answer)]
    }

def log_knowledge_gap(state: State):
    evidence = state["evidence"]
    gap = {
        "query": state["query_rewrite"],
        "status": evidence.Status,
        "reason": evidence.Reason,
    }
    gap_id, action = save_knowledge_gap(gap)
    gap["gap_id"] = gap_id
    gap["action"] = action

    if action == "created":
        gap["message"] = "New knowledge gap recorded for administrator review."
    else:
        gap["message"] = "Existing knowledge gap updated. Occurrence count increased."

    return {
        "knowledge_gap": gap
    }
