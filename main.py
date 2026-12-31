import os
from dotenv import load_dotenv
load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from tavily import TavilyClient

tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search result
    """
    print(f"Searching for query: {query}")
    return tavily.search(query=query)

llm = ChatOpenAI(
    model=os.environ["HAI_OPENAI_MODEL"],
    base_url=os.environ["HAI_OPENAI_URL"],
    api_key=os.environ["HAI_API_KEY"],
)

tools = [search]
#tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools)

def main():
    result = agent.invoke({"messages": HumanMessage("Search for 3 job postings for an ai engineer using langchain")})

if __name__ == "__main__":
    main()
