# Kubernetes RAG Assistant ☸️

A **Retrieval-Augmented Generation (RAG) system** that answers Kubernetes questions using official documentation with **hybrid retrieval, reranking, and source citations**.

Built using modern LLM tooling and retrieval techniques to provide **accurate, grounded answers** instead of hallucinations.

---

## 🚀 Features

* **Hybrid Retrieval**

  * Dense vector search using `sentence-transformers/all-mpnet-base-v2`
  * Sparse search using BM25
  * Combined using ensemble retrieval

* **Cross-Encoder Reranking**

  * Uses `BAAI/bge-reranker-base`
  * Improves relevance of retrieved documents before passing to the LLM

* **Grounded Responses with Citations**

  * Answers include references like `[1]`, `[2]`
  * Sources are displayed to the user

* **Streaming LLM Responses**

  * Uses Groq-hosted LLM `openai/gpt-oss-120b`

* **Interactive Chat UI**

  * Built with Streamlit

* **RAG Evaluation**

  * Evaluation pipeline using Ragas metrics:

    * Faithfulness
    * Answer Relevancy
    * Context Precision
    * Context Recall

---

## 🧠 System Architecture

```mermaid
flowchart TD

A[User Query]
B[Hybrid Retrieval<br/>BM25 + Vector Search]
C[Cross Encoder Reranker<br/>BAAI/bge-reranker-base]
D[Top Relevant Context Chunks]
E[Prompt Injection with Citations]
F[LLM Answer Generation<br/>Groq - openai/gpt-oss-120b]
G[Streamlit Chat UI]

A --> B
B --> C
C --> D
D --> E
E --> F
F --> G
```

## 🛠 Tech Stack

* Python
* LangChain
* Groq LLM API
* Chroma Vector Database
* Sentence Transformers
* FlagEmbedding (BGE Reranker)
* Streamlit
* Ragas

---

## 📂 Project Structure

```
RAG/
│
├── app.py               # RAG agent with retrieval + reranking
├── retrieve_data.py     # Hybrid retriever (BM25 + Vector)
├── evaluation.py        # RAG evaluation using Ragas
├── evaluation_data.py   # Evaluation dataset
├── ui.py                # Streamlit chat interface
│
├── chroma_db/           # Persisted vector database
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Clone the repository

```
git clone https://github.com/YOUR_USERNAME/kubernetes-rag-assistant.git
cd kubernetes-rag-assistant
```
### 2. Download the required packages

uv sync

### 3. Configure environment variables

Create `.env`

```
GROQ_API_KEY=your_api_key_here
```

---

## ▶️ Running the Application

### Start the Streamlit UI

```
streamlit run ui.py
```

Then open:

```
http://localhost:8501
```

---

## 📊 Running Evaluation

```
python evaluation.py
```

Example output:

```
Faithfulness: 0.91
Answer Relevancy: 0.88
Context Precision: 0.84
Context Recall: 0.86
```

---

## 📸 Example

User question:

```
What are the main entities in Kubernetes?
```

Assistant response:

```
Kubernetes defines several core entities:

• Pod — the smallest deployable unit that runs containers [1]  
• Service — provides stable networking to pods [2]  
• Deployment — manages replicas and updates [3]
```

Sources:

```
[1] kubernetes_docs/pods.md
[2] kubernetes_docs/services.md
[3] kubernetes_docs/deployments.md
```

---

## 📈 Future Improvements

* Multi-query retrieval for improved recall
* Observability using LangSmith
* Retrieval debugging panel in UI
* Query caching for faster responses

---

## ⭐ If you found this useful

Please consider starring the repository.
