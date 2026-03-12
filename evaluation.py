from ragas import evaluate
from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from datasets import Dataset
from langchain_groq import ChatGroq

from evaluation_data import eval_data
from app import agent, retriever, reranker
from dotenv import load_dotenv

load_dotenv()

questions=[]
answers=[]
contexts=[]
ground_truths=[]

eval_llm = ChatGroq(model="openai/gpt-oss-120b")

def retrieve_with_rerank(query):
        docs = retriever.invoke(query)

        pairs = [[query, doc.page_content] for doc in docs]
        scores = reranker.compute_score(pairs)

        ranked = sorted(
            zip(docs, scores),
            key=lambda x: x[1],
            reverse=True
        )
        return [doc for doc, score in ranked[:3]]

for item in eval_data:
    q = item["question"]
    docs = retrieve_with_rerank(q)
    
    context=[doc.page_content for doc in docs]

    response = agent.invoke({"messages": [{"role": "user", "content": q}]})
    answer= response["messages"][-1].content

    questions.append(q)
    answers.append(answer)
    contexts.append(context)
    ground_truths.append(item["ground_truth"])

dataset = Dataset.from_dict({
    "question": questions,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": ground_truths
})


result = evaluate(
    dataset,
    metrics=[
        Faithfulness(llm=eval_llm),
        AnswerRelevancy(llm=eval_llm),
        ContextPrecision(),
        ContextRecall()
    ]
)

print(result)