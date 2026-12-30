from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.graph import add_messages
from chains import generate_chain, reflect_chain

load_dotenv()

GENERATE = "generate"
REFLECT = "reflect"

class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def generate_node(state: MessageGraph):
    """
    Generate a new tweet based on the user's request.
    """
    return {"messages": generate_chain.invoke({"messages": state["messages"]})}


def reflect_node(state: MessageGraph):
    """
    Reflect on the generated tweet and provide feedback.
    """
    res = reflect_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=res.content)]}

def should_continue(state: MessageGraph):
    """
    Determine whether to continue the process based on the user's feedback.
    """
    if len(state["messages"]) > 6:
        return END
    return REFLECT

builder = StateGraph(MessageGraph)
builder.add_node(GENERATE, generate_node)
builder.add_node(REFLECT, reflect_node)
builder.set_entry_point(GENERATE)
builder.add_conditional_edges(
    GENERATE,
    should_continue,
    {END: END, REFLECT: REFLECT}
)
builder.add_edge(REFLECT, GENERATE)
graph =builder.compile()
graph.get_graph().draw_mermaid_png(output_file_path = "twitter_influencer_graph.png")

if __name__ == "__main__":
    print("Hello LangGraph")
    inputs = {
        "messages": [
            HumanMessage(
                content="""Make this tweet better:"
                                    @LangChainAI
            — newly Tool Calling feature is seriously underrated.

            After a long wait, it's  here- making the implementation of agents across different models with function calling - super easy.

            Made a video covering their newest blog post

                                  """
            )
        ]
    }
    response = graph.invoke(inputs)
    print(response)
