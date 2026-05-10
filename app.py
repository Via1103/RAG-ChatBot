import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

# Initialize FIRST
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.title("📄 Chat with your PDF")
st.caption("Powered by LangChain + Groq (Llama 3) — 100% Free")

@st.cache_resource
def load_retriever():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore.as_retriever(search_kwargs={"k": 3})

@st.cache_resource
def load_llm():
    return ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.2)

def ask(question, chat_history):
    retriever = load_retriever()
    llm = load_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant. Answer the question using 
the context provided. Use the conversation history to understand follow-up 
questions. Be conversational and friendly.

Context from document:
{context}"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    # Build context manually
    docs = retriever.invoke(question)
    context = "\n\n".join([d.page_content for d in docs])

    messages = prompt.format_messages(
        context=context,
        chat_history=chat_history,
        question=question
    )

    response = llm.invoke(messages)
    return response.content

# Display existing messages
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if question := st.chat_input("Ask anything about your PDF..."):
    st.session_state.messages.append({"role": "user", "content": question})
    st.chat_message("user").write(question)

    with st.spinner("Thinking..."):
        answer = ask(question, st.session_state.chat_history)

    # Update memory
    st.session_state.chat_history.append(HumanMessage(content=question))
    st.session_state.chat_history.append(AIMessage(content=answer))

    # Keep last 10 exchanges
    if len(st.session_state.chat_history) > 20:
        st.session_state.chat_history = st.session_state.chat_history[-20:]

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.chat_message("assistant").write(answer)