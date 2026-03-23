from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
import os
from rag_pipeline import answer_query_stream, initialize_rag

app = FastAPI(title="AML Chatbot API")

@app.on_event("startup")
async def startup_event():
    print("Booting up AI Reasoning Engine and Vector DB. This may take a moment...")
    try:
        initialize_rag()
        print("Model pipeline successfully pre-loaded into memory!")
    except Exception as e:
        print(f"Failed to pre-load RAG: {e}")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

class ChatRequest(BaseModel):
    message: str

@app.get("/")
async def get_index():
    return FileResponse("static/index.html")

def safe_stream_wrapper(query: str):
    import traceback
    try:
        # Evaluate sync stream from RAG and encode tokens as utf-8 bytes safely inside threadpool
        for chunk in answer_query_stream(query):
            if isinstance(chunk, str):
                yield chunk.encode("utf-8")
            else:
                yield str(chunk).encode("utf-8")
    except Exception as e:
        print("STREAM ENGINE CRASHED:", traceback.format_exc())
        error_msg = f"System Error: {str(e)}"
        yield error_msg.encode("utf-8")

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    return StreamingResponse(safe_stream_wrapper(request.message), media_type="text/plain")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=False)
