import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_voyageai import VoyageAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter


load_dotenv()

if __name__ == '__main__':
    print("Ingesting...")

    # Load the text data from a file
    loader = UnstructuredLoader(file_path="mediumblog1.txt",
                                chunking_strategy="basic",
                                max_characters=1000000)
    document = loader.load()

    # Split the text into smaller chunks
    print("Splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(document)
    print(f"Number of text chunks: {len(texts)}")

    # Create embeddings for the text chunks
    embeddings = VoyageAIEmbeddings(model="voyage-4-lite",
                                    api_key=os.environ.get("VOYAGE_API_KEY"))

    print("Ingesting...")
    pinecone = PineconeVectorStore.from_documents(
        documents=texts,
        embedding=embeddings,
        index_name=os.environ.get("INDEX_NAME")
    )

    print("Finished")

