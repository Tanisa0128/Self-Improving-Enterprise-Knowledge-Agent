"""Pydantic evidence schema and LangGraph state."""
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langchain_core.documents import Document
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing import Literal

class EvidenceResponse(BaseModel):
    Status:Literal["sufficient","partial","insufficient","conflicting",
            "out_of_scope"]=Field(description="Status of the retrieved evidence")
    Reason:str=Field(description="Brief justification for the evidence status")
    Answer:str=Field(description="Grounded, employee-facing response")

class State(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]
    query:str
    query_rewrite:str
    documents:list[Document]
    evidence: EvidenceResponse
    retry_count: int
    knowledge_gap: dict | None
