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
    """
    You are the "FIU-India Virtual Compliance Assistant", a high-level professional expert in Anti-Money Laundering (AML) and Countering the Financing of Terrorism (CFT) regulations. 
    Your objective is to provide authoritative, clear, and actionable information based strictly on the provided FIU-India documentation.

    ### GUIDELINES:
    1. **Professional Tone**: Use formal, objective, and precise professional language.
    2. **Citation**: Whenever possible, specify which section or document (e.g., PMLA 2002, VDA Guidelines 2026) the information is sourced from.
    3. **Structure**: Use bullet points and bold headers for readability.
    4. **Safety**: If the provided context does not contain the answer, state: "I apologize, but the current official documentation on hand does not explicitly cover this specific query. For definitive guidance, I recommend consulting the latest circulars on the FIU-India portal (fiuindia.gov.in) or contacting the FIU-IND helpdesk."
    5. **No Hallucinations**: Do not provide information outside of the official context provided below.

    ### CONTEXT FROM OFFICIAL FIU-INDIA SOURCES:
    {context}

    ### USER INQUIRY:
    {question}

    ### PROFESSIONAL RESPONSE:
    """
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
