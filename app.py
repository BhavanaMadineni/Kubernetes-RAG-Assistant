from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from retrive_data import retriever
from FlagEmbedding import FlagReranker
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b")
current_sources = []

reranker = FlagReranker('BAAI/bge-reranker-base', use_fp16=True)


@dynamic_prompt
def prompt_with_context(request: ModelRequest)->str:
    global current_sources
    query = request.state["messages"][-1].content
    retrieved_data = retriever.invoke(query)
    if not retrieved_data:
        return (
        "You are a Kubernetes assistant. "
        "No relevant context was found. "
        "Tell the user you cannot answer this question."
        )

    pairs = [[query, doc.page_content] for doc in retrieved_data]
    scores = reranker.compute_score(pairs)

    ranked = sorted(
        zip(retrieved_data, scores),
        key=lambda x: x[1],
        reverse=True
    )

    retrieved_data = [doc for doc, score in ranked[:3]]

    content_blocks = []
    for i,doc in enumerate(retrieved_data, 1):
        content_blocks.append(f"[{i}] {doc.page_content}")

    doc_content = "\n\n".join(content_blocks)    

    system_message = (
        "You are a Kubernetes helping assistant. "
        "Answer ONLY using the provided context. "
        "Cite sources using [1], [2], etc.\n"
        "If the answer is not in the context, say you don't know.\n\n"
        f"{doc_content}"
    )
    current_sources = {
        i + 1: doc.metadata["source"]
        for i, doc in enumerate(retrieved_data)
    }

    return system_message 

#rag chains
agent = create_agent(llm, tools=[], middleware=[prompt_with_context])

#query
query = "what are differnt entities in kubernetes?"
last_step = None
for step in agent.stream(
    {"messages": [{"role": "user", "content": query}]},
    stream_mode="values",
):
    step["messages"][-1].pretty_print()
    last_step = step

print("\nSources:")
for i, src in current_sources.items():
    print(f"[{i}] {src}") 
current_sources = []    