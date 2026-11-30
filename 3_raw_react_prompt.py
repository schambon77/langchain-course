from dotenv import load_dotenv
from langsmith import traceable
import ollama
import re
import inspect


MAX_ITERATIONS = 10

load_dotenv()

prices = {
    "laptop": 999,
    "headphones": 299,
    "keyboard": 99
}

tiers = {
    "bronze": 5,
    "silver": 10,
    "gold": 15
}

@traceable(name="Get Product Price Tool", run_type="tool")
def get_product_price(product_name: str) -> float:
    """
    Get the price of a product from the catalog.
    """
    print(f"Getting price for product: {product_name}")
    return prices.get(product_name, 0)

@traceable(name="Apply Discount Tool", run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """
    Apply a discount to a price.
    """
    print(f"Applying discount {discount_tier} to price: {price}")
    price = float(price)
    discount = tiers.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)

tools = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount
}

def get_tool_descriptions(tools):
    tools_definition = []
    for tool_name, tool_func in tools.items():
        original_func = getattr(tool_func, "__wrapped__", tool_func)
        signature = inspect.signature(original_func)
        description = inspect.getdoc(tool_func) or ""
        tools_definition.append(f"{tool_name}{signature} - {description}")
    return "\n".join(tools_definition)

tool_descriptions = get_tool_descriptions(tools)
tool_names = ", ".join(tools.keys())

react_prompt = f"""
STRICT RULES — you must follow these exactly:
1. NEVER guess or assume any product price. You MUST call get_product_price first to get the real price.
2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the exact price returned by get_product_price — do NOT pass a made-up number.
3. NEVER calculate discounts yourself using math. Always use the apply_discount tool.
4. If the user does not specify a discount tier, ask them which tier to use — do NOT assume one.

Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action, as comma separated values
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought:"""

@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(model, messages, options):
    return ollama.chat(model=model, messages=messages, options=options)

@traceable(name="Ollama Agent Loop")
def run_agent(question: str):

    print(f"Question: {question}")
    print(f"=" * 60)

    prompt = react_prompt.format(question=question)
    scratchpad = ""

    for iteration in range(MAX_ITERATIONS):
        print(f"Iteration {iteration + 1}")

        fullprompt = prompt + scratchpad
        options = {"stop": ["\nObservation"], "temperature": 0}

        response = ollama_chat_traced(model="qwen3:1.7b", 
                                      messages=[{"role": "user", "content": fullprompt}], 
                                      options=options)

        output = response.message.content
        print(f"LLM output:\n{output}")

        print(f"[Parsing] Searching for final answer in output...")
        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)

        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print(f"[Parsed] Final answer found: {final_answer}")
            print(f"=" * 60)
            print(f"Final answer: {final_answer}")
            return final_answer

        print(f"[Parsing] Searching for Action and Action Input in output...")
        action_match = re.search(r"Action:\s*(.+)", output)
        action_input_match = re.search(r"Action Input:\s*(.+)", output)

        if not action_match or not action_input_match:
            print(f"[Parsing] ERROR: No Action or Action Input found. Unable to proceed.")
            break

        tool_name = action_match.group(1).strip()
        tool_args_raw = action_input_match.group(1).strip()
        print(f"[Tool selected] {tool_name} with raw args: {tool_args_raw}")

        raw_args = [x.strip() for x in tool_args_raw.split(",")]
        args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]

        print(f"[Tool calling] {tool_name}{args}")

        if tool_name not in tools:
            observation = f"Error: Tool {tool_name} not found."
        else:
            observation = str(tools[tool_name](*args))

        print(f"[Tool observation] {observation}")

        scratchpad += f"{output}\nObservation: {observation}\nThought:"
        
    print("Max iterations reached without a final answer.")
    return None

if __name__ == "__main__":
    print("Hello Langchain Agent (.bind_tools)")
    question = "What is the price of a laptop with a silver discount?"
    result = run_agent(question)



