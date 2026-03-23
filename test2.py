import asyncio
from rag_pipeline import answer_query_stream
import traceback

async def test():
    print("Starting generator...")
    try:
        async for chunk in answer_query_stream("hello"):
            print("[CHUNK]", chunk)
    except Exception as e:
        print("EXCEPTION CAUGHT:")
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test())
