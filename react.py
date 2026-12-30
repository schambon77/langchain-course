import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_tavily import TavilySearch

load_dotenv()

@tool
def triple(number: float) -> float:
    """    
    param number: a number to triple
    returns: the triple of the input number
    """
    return float(number) * 3

tools = [TavilySearch(max_results = 1), triple]

llm = ChatAnthropic(model="claude-opus-4-8", api_key=os.environ.get("ANTHROPIC_API_KEY")).bind_tools(tools)

