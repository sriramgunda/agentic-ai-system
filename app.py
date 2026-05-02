import streamlit as st
from orchestrator import run_agent
from rag_pipeline import HybridRAG
from langchain.document_loaders import TextLoader
from dotenv import load_dotenv

load_dotenv()

# Load documents
loader = TextLoader("data/knowledge_base.txt")
docs = loader.load()

rag_pipeline = HybridRAG(docs)

st.title("Agentic AI System")

query = st.text_input("Enter your query")

if st.button("Submit"):
    response = run_agent(query, rag_pipeline)
    st.write(response)