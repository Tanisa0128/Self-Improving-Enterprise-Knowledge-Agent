"""Load, split, embed and retrieve enterprise policy documents."""
from langchain_community.document_loaders import PyPDFDirectoryLoader,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from models import embed
import re

from config import (
    POLICY_DIR, CHROMA_DIR, EMBEDDING_MODEL,
    CHUNK_SIZE, CHUNK_OVERLAP, INITIAL_K,
)

def extract_policy_id(text):
    match = re.search(r"([A-Z]+-\d{3})\s*\|\s*Version", text)
    if match:
        return match.group(1)
    return None

def build_vector_store():
    vector_store = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embed,
    )

    # Reuse the persisted collection instead of inserting duplicate documents.
    if vector_store._collection.count() == 0:
        if not POLICY_DIR.is_dir():
            raise FileNotFoundError(f"Policy directory not found: {POLICY_DIR}")

        documents = PyPDFDirectoryLoader(str(POLICY_DIR)).load()
        if not documents:
            raise ValueError(f"No readable policy PDF pages found in {POLICY_DIR}")

        for doc in documents:
            policy_id = extract_policy_id(doc.page_content)
            if policy_id is None:
                raise ValueError(f"Policy ID not found in {doc.metadata['source']}")
            doc.metadata["policy_id"] = policy_id

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        chunk = splitter.split_documents(documents)
        vector_store.add_documents(chunk)

    print("Stored documents:", vector_store._collection.count())
    return vector_store


vector_store = build_vector_store()
retriever = vector_store.as_retriever(search_kwargs={"k": INITIAL_K})


def index_policy(file_name):
    file_path = POLICY_DIR / file_name

    # Load the selected PDF
    documents = PyPDFLoader(str(file_path)).load()
    if not documents:
        raise ValueError("Policy document is empty.")
    
    # Extract the policy ID from the first page
    policy_id = extract_policy_id(documents[0].page_content)
    if policy_id is None:
        raise ValueError("Policy ID could not be identified.")

    # Attach the policy ID to every page
    for doc in documents:
        doc.metadata["policy_id"] = policy_id

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("No readable policy content found.")
    vector_store.add_documents(chunks)

    return len(chunks)
