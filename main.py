import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_voyageai import VoyageAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from operator import itemgetter
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

print("Initializing...")

embeddings = VoyageAIEmbeddings(model="voyage-4-lite",
                                api_key=os.environ.get("VOYAGE_API_KEY"))
llm = ChatAnthropic(model="claude-opus-4-5")

vector_store = PineconeVectorStore(
    embedding=embeddings,
    index_name=os.environ.get("INDEX_NAME"))

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context: {context}
    Question: {question}
    Provide a detailed answer:""")

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

def retrieval_chain_without_lcel(question: str):
    docs = retriever.invoke(question)
    context = format_docs(docs)
    messages = prompt_template.format_messages(context=context, question=question)
    response = llm.invoke(messages)
    return response.content

def retrieval_chain_with_lcel():
    retrieval_chain = (
        RunnablePassthrough.assign(context=itemgetter("question") | retriever | format_docs) |
        prompt_template |
        llm |
        StrOutputParser()
    )
    return retrieval_chain

if __name__ == '__main__':
    print("Retrieving...")
    question = "What is Pinecone in machine learning?"
    
    # print(f"=" * 60)
    # print("LLM invocation without retrieval:")
    # print(f"=" * 60)
    # result_raw = llm.invoke([HumanMessage(content=question)])
    # print("Answer: ", result_raw.content)

    # print(f"=" * 60)
    # print("Retrieval-based without LangChain's LCEL:")
    # print(f"=" * 60)
    # result_retrieval__without_lcel = retrieval_chain_without_lcel(question)
    # print(f"Answer: {result_retrieval__without_lcel}")

    print(f"=" * 60)
    print("Retrieval-based with LangChain's LCEL:")
    print(f"=" * 60)
    result_retrieval_with_lcel = retrieval_chain_with_lcel().invoke({"question": question})
    print(f"Answer: {result_retrieval_with_lcel}")
