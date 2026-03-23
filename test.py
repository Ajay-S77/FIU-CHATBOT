from rag_pipeline import answer_query_stream
import traceback

try:
    generator = answer_query_stream('hello')
    print("Generator initialized successfully.", generator)
    
    for chunk in generator:
        print("CHUNK:", repr(chunk))
        
except Exception as e:
    print("EXCEPTION OCCURRED!!!")
    print(traceback.format_exc())
