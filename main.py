from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool

@tool
def search_database(query: str, limit: int = 10) -> str:
    """Search the customer database for records matching the query.

    Args:
        query: Search terms to look for
        limit: Maximum number of results to return
    """
    return f"Found {limit} results for '{query}'"

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = [search_database]
agent = create_agent("openai:gpt-5", tools=tools)

def main():
    print("Hello, Agentic AI System!")
    result = agent.invoke({"messages": [
        SystemMessage(content="You are a helpful assistant that can search the customer database."),
        HumanMessage(content="Find all customers named 'John' and return their contact info.")
        ]
        }
    )
    print(result)

if __name__ == "__main__":
    main()