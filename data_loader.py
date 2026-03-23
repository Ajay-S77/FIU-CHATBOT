import os
import pickle
import time
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "data"
DOCS_CACHE_FILE = "fiu_docs_raw.pkl"
VECTOR_CACHE_FILE = "fiu_vectorstore.pkl"

def make_sure_data_dir_exists():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

def get_fiu_vectorstore():
    # 1. Check if we already have a fully initialized and embedded vectorstore in cache
    if os.path.exists(VECTOR_CACHE_FILE):
        print("Loading FULLY INITIALIZED Vectorstore from local cache (Instant)...")
        try:
            with open(VECTOR_CACHE_FILE, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Failed to load vector cache: {e}. Re-initializing...")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
        print("Warning: Assuming placeholder API key. Using FakeEmbeddings to prevent crashes.")
        embeddings = FakeEmbeddings(size=768)
    else:
        # Verified working model: models/gemini-embedding-001
        try:
            embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        except Exception as e:
            print(f"Error initializing embeddings: {e}")
            embeddings = FakeEmbeddings(size=768)
            
    documents = []
    
    # 2. Load or Scrape documents
    if os.path.exists(DOCS_CACHE_FILE):
        print("Loading pre-scraped FIU documents from local cache...")
        with open(DOCS_CACHE_FILE, 'rb') as f:
            documents = pickle.load(f)
    else:
        print("Document cache not found. Scraping FIU Portal...")
        make_sure_data_dir_exists()
        
        # Load from local PDFs if any
        for filename in os.listdir(DATA_DIR):
            if filename.endswith(".pdf"):
                file_path = os.path.join(DATA_DIR, filename)
                print(f"Loading local PDF: {file_path}")
                try:
                    loader = PyPDFLoader(file_path)
                    documents.extend(loader.load())
                except Exception as e:
                    print(f"Failed to load {file_path}: {e}")
                
        fiu_urls = [
            "https://fiuindia.gov.in/files/downloads/Faqs.html",
            "https://fiuindia.gov.in/files/AML_Legislation/aml_legislation.html",
            "https://fiuindia.gov.in/files/AML_Legislation/rules_aml.html",
            "https://fiuindia.gov.in/files/AML_Legislation/PMLA_2002.html",
            "https://fiuindia.gov.in/files/Downloads/guidelines.html",
            "https://fiuindia.gov.in/whats-new.html",
            "https://fiuindia.gov.in/publications.html",
            "https://fiuindia.gov.in/site-map.html"
        ]
        
        # Add high-value dedicated PDF links for processing
        fiu_pdfs = [
            "https://fiuindia.gov.in/downloads/aml-cft-guidelines-for-vda-sps.pdf"
        ]
        
        for url in fiu_urls:
            try:
                print(f"Scraping: {url}")
                loader = WebBaseLoader(url)
                documents.extend(loader.load())
            except Exception as e:
                print(f"Could not load {url}: {e}")

        for pdf_url in fiu_pdfs:
            try:
                print(f"Loading online PDF: {pdf_url}")
                loader = PyPDFLoader(pdf_url)
                documents.extend(loader.load())
            except Exception as e:
                print(f"Could not load PDF {pdf_url}: {e}")
                
        if documents:
            try:
                with open(DOCS_CACHE_FILE, 'wb') as f:
                    pickle.dump(documents, f)
            except: pass
                
    if not documents:
        # Placeholder
        from langchain_core.documents import Document
        documents = [Document(page_content="FIU India AML rules and legislation system.", metadata={"source":"system"})]
        
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)
    
    print(f"Generating pure-python in-memory vector embeddings for {len(splits)} chunks...")
    
    vectorstore = InMemoryVectorStore(embeddings)
    
    # VERY CONSERVATIVE BATCHING for Gemini Free Tier (100 RPM)
    # We use batch size 5 with a 2 second delay = approx 150 docs/min theoretically, 
    # but the API might count it differently. Let's do even safer: 
    # Batch size 5 with 4 second delay = 75 docs/min.
    
    batch_size = 5
    for i in range(0, len(splits), batch_size):
        batch = splits[i:i + batch_size]
        print(f"Indexing batch {i//batch_size + 1}/{(len(splits)-1)//batch_size + 1}...")
        try:
            vectorstore.add_documents(batch)
        except Exception as e:
            if "exhausted" in str(e).lower() or "quota" in str(e).lower():
                print("Rate limit reached. Waiting 65 seconds...")
                time.sleep(65)
                vectorstore.add_documents(batch) # Retry
            else:
                raise e
        time.sleep(2) # Normal delay
    
    # 3. Cache the FULLY EMBEDDED vectorstore to disk
    print(f"Persistence: Saving fully embedded vectorstore to local cache...")
    try:
        with open(VECTOR_CACHE_FILE, 'wb') as f:
            pickle.dump(vectorstore, f)
    except Exception as e:
        print(f"Failed to cache vectorstore: {e}")
        
    return vectorstore
