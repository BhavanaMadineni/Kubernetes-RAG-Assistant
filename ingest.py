from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
import os
from dotenv import load_dotenv

load_dotenv()

os.environ["USER_AGENT"] = "rag-kubernetes-bot"

#acraping and loading
loader = WebBaseLoader(web_paths=("https://kubernetes.io/docs/concepts/","https://kubernetes.io/docs/concepts/workloads/pods/",
                                  "https://kubernetes.io/docs/concepts/services-networking/service/","https://kubernetes.io/docs/concepts/workloads/controllers/deployment/",
                                  "https://kubernetes.io/docs/concepts/architecture/nodes/"))
docs = loader.load()

#splitting
text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap=200)
chunks = text_splitter.split_documents(docs)
print(len(chunks))

bmRetriver = BM25Retriever.from_documents(chunks)

#embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
#store in chromadb
Chroma.from_documents(
    chunks,
    embeddings,
    persist_directory="chroma_db"
)


 