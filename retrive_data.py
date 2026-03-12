from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document

#embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

vector_store = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)
vector_retriever = vector_store.as_retriever(
    search_type = "mmr",
    search_kwargs={"k":10}
)

data = vector_store.get()
docs = [
    Document(page_content=text, metadata=meta)
    for text,meta in zip(data["documents"], data["metadatas"])
]

bmRetriver = BM25Retriever.from_documents(docs, k=10)

retriever = EnsembleRetriever(
    retrievers=[bmRetriver, vector_retriever],
    weights=[0.4, 0.6]
)




 