"""Command-line entry point for the enterprise knowledge agent."""
from langchain_core.messages import HumanMessage
from rich.console import Console
from database import initialize_db
from rich.markdown import Markdown

from workflow import graph
from session_manager import (
    create_session, start_execution, end_execution, start_cleanup_worker,
)

def ask_question(query,config):
    status= start_execution(config)
    if status =='busy':
        return "Please wait for the current response"

    if status =='expired':
        return "This Conversation has expired please start new"

    try:
        result = graph.invoke(
            {
                "query": query,
                "messages": [HumanMessage(content=query)],
                "retry_count": 0,
                "knowledge_gap": None
            },
            config={ **config,
                    "run_name": "NovaTech | Policy Assistant"}
        )
        return result["messages"][-1].content
    finally:
        end_execution(config)

def main():
    initialize_db()
    start_cleanup_worker()
    config = create_session()
    console = Console()

    while True:
        query = input("Enter your question: ")
        print("User Question: ", query)

        if query.strip().lower() == "exit":
            print("Conversation ended.")
            break

        if not query.strip():
            continue

        response = ask_question(query, config)
        console.print(Markdown(response))


if __name__ == "__main__":
    main()
