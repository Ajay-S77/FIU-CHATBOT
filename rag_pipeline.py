import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from data_loader import get_fiu_vectorstore

load_dotenv()

# Thread-safe pure-python global vector store
vectorstore = None

def initialize_rag():
    global vectorstore
    if vectorstore is None:
        vectorstore = get_fiu_vectorstore()

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def answer_query_stream(query: str):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
        yield "System Warning: I am currently missing my Gemini API Key. Please provide it in the `.env` file to enable AI responses."
        return
        
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.2)
        
    global vectorstore
    if vectorstore is None:
        print("Vectorstore is None in answer_query_stream, attempting to initialize...")
        initialize_rag()
        if vectorstore is None:
            yield "System Warning: Vector store is not properly initialized. Make sure data is loaded."
            return

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    prompt = PromptTemplate.from_template(
        "Use the following context to answer the question about AML and FIU policies.\n"
        "If you don't know the answer, say you don't know.\n\n"
        "Context: {context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )
    
    qa_chain = (
        RunnableParallel(context=retriever | format_docs, question=RunnablePassthrough())
        | prompt
        | llm
        | StrOutputParser()
    )
    
    try:
        # Using native synchronous stream mapping inside Starlette's threadpool worker safely
        for chunk in qa_chain.stream(query):
            yield chunk
    except Exception as e:
        yield f"\n\nSystem Error: {str(e)}"
