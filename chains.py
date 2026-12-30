from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_anthropic import ChatAnthropic
import os
from dotenv import load_dotenv

load_dotenv()

reflection_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a viral twitter influencer grading a tweet. Generate critique and recommendations for the user's tweet."
        "Always provide detailed recommendations, including requests for length, virality, style, etc.",    
    ),
    MessagesPlaceholder(variable_name="messages"),
    ("human", "Critique the latest version of the tweet above and give your recommendations.")
])

generation_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a twitter techie influencer assistant tasked with writing excellent twitter posts."
        " Generate the best twitter post possible for the user's request."
        " If the user provides critique, respond with a revised version of your previous attempts.",
    ),
    MessagesPlaceholder(variable_name="messages"),
])

llm = ChatAnthropic(model="claude-opus-4-8", 
                    api_key=os.environ.get("ANTHROPIC_API_KEY"))

generate_chain = generation_prompt | llm
reflect_chain = reflection_prompt | llm

