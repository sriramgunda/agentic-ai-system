from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, Tool
from pydantic import BaseModel
from tools.healthcheck import health_check
from tools.log_analyzer import analyze_logs

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

tools = [
    Tool.from_function(health_check),
    Tool.from_function(analyze_logs),
]

# ✅ Structured Output Schema
class QueryClassification(BaseModel):
    type: str          # "RAG" or "ACTION"
    confidence: float  # 0 to 1


def classify_query(query: str) -> QueryClassification:
    structured_llm = llm.with_structured_output(QueryClassification)

    prompt = f"""
    Classify the query into:
    - RAG → informational, explanation, knowledge-based
    - ACTION → requires tool execution (health check, logs, actions)

    Also provide confidence score (0 to 1).

    Query: {query}
    """

    return structured_llm.invoke(prompt)


def run_agent(query, rag_pipeline=None):
    classification = classify_query(query)

    print(f"[DEBUG] Type: {classification.type}, Confidence: {classification.confidence}")

    # ✅ Confidence threshold logic
    if classification.confidence < 0.6:
        return "Low confidence in classification. Please rephrase."

    if classification.type == "ACTION":
        agent = initialize_agent(
            tools,
            llm,
            agent="zero-shot-react-description",
            verbose=True
        )
        return agent.run(query)

    elif classification.type == "RAG":
        docs = rag_pipeline.retrieve(query)

        context = "\n".join([doc.page_content for doc in docs])

        final_prompt = f"""
        Answer the question using context below:

        Context:
        {context}

        Query:
        {query}
        """

        return llm.invoke(final_prompt).content