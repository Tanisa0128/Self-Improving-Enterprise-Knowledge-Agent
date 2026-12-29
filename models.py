"""LLM initialization and structured answer generation."""
from config import MODEL
from schemas import EvidenceResponse
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from config import EMBEDDING_MODEL
from langchain_groq import ChatGroq

embed = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

llm = ChatGroq(model=MODEL, temperature=0)
structured_llm = llm.with_structured_output(
    EvidenceResponse, method="json_mode"
)
