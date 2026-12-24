from dotenv import load_dotenv
from langgraph.graph import MessagesState
from react import llm, tools
from langgraph.prebuilt import ToolNode

SYSTEM_MESSAGE = """You are a helpful AI assistant that answers questions using tools."""

def run_agent_reasoning(state: MessagesState) -> MessagesState:
    """
    Run the agent reasoning process using the provided state.
    
    Args:
        state: The current state of messages and tools.
        
    Returns:
        Updated MessagesState after processing the reasoning.
    """
    response = llm.invoke({"role": "system", "content": SYSTEM_MESSAGE}, *state["messages"])
    return {"messages": state["messages"]}

tool_node = ToolNode(tools)
