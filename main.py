import os
from dotenv import load_dotenv
load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from tavily import TavilyClient
from typing import List
from pydantic import Field, BaseModel

class Source(BaseModel):
    """Schema for a source used by the agents"""

    url:str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer:str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")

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

agent = create_agent(model=llm, tools=tools,response_format=AgentResponse)

def main():
    result = agent.invoke({"messages": HumanMessage("Search for 3 job postings for an ai engineer using langchain")})
    print(result)

if __name__ == "__main__":
    main()
