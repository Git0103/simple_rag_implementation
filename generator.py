# generate.py
from langchain_google_genai import ChatGoogleGenerativeAI

def generate_answer(query, context):
    llm = ChatGoogleGenerativeAI(model="gpt-4o-mini")
    prompt = f"Answer the following question based on the context below:\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    response = llm.invoke(prompt)
    return response.content
