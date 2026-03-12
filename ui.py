import streamlit as st
from app import agent, current_sources

st.set_page_config(page_title="Ask Kubernetes BOT", page_icon="☸️")
st.title("Ask Kubernetes BOT ☸️")
st.write("Hybrid RAG with reranking and citations")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

prompt = st.chat_input("Ask a Kubernetes question")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # assistant response
    with st.chat_message("assistant"):

        response = agent.invoke({
            "messages": [{"role": "user", "content": prompt}]
        })

        answer = response["messages"][-1].content
        st.write(answer)

        if current_sources:
            st.markdown("### Sources")
            for i, src in current_sources.items():
                st.write(f"[{i}] {src}")

    st.session_state.messages.append({"role": "assistant", "content": answer})