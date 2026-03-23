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
VECTOR_CACHE_FILE = "fiu_vector_data.pkl"

def make_sure_data_dir_exists():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

def get_fiu_vectorstore():
    api_key = os.getenv("GEMINI_API_KEY")
    # Verify embeddings object
    if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
        embeddings = FakeEmbeddings(size=768)
    else:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)

    # 1. Check if we already have a fully initialized and embedded vector data in cache
    if os.path.exists(VECTOR_CACHE_FILE):
        print("Loading INITIALIZED Vector data from local cache...")
        try:
            with open(VECTOR_CACHE_FILE, 'rb') as f:
                raw_store = pickle.load(f)
            # Reconstruct the InMemoryVectorStore from the list of (id, data)
            vectorstore = InMemoryVectorStore(embeddings)
            # InMemoryVectorStore.store is a dict, so we can just re-assign it
            vectorstore.store = raw_store 
            print(f"Successfully loaded {len(vectorstore.store)} vectors from cache.")
            return vectorstore
        except Exception as e:
            print(f"Failed to load vector cache: {e}. Re-initializing...")

    documents = []
    
    # 2. Load or Scrape documents
    if os.path.exists(DOCS_CACHE_FILE):
        print("Loading pre-scraped FIU documents from local cache...")
        with open(DOCS_CACHE_FILE, 'rb') as f:
            documents = pickle.load(f)
    else:
        print("Document cache not found. Scraping FIU Portal...")
        make_sure_data_dir_exists()
        
        fiu_urls = [
            "https://fiuindia.gov.in/files/downloads/Faqs.html",
            "https://fiuindia.gov.in/files/AML_Legislation/aml_legislation.html",
            "https://fiuindia.gov.in/files/AML_Legislation/rules_aml.html",
            "https://fiuindia.gov.in/files/AML_Legislation/PMLA_2002.html",
            "https://fiuindia.gov.in/files/Downloads/guidelines.html",
            "https://fiuindia.gov.in/whats-new.html",
            "https://fiuindia.gov.in/publications.html"
        ]
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://fiuindia.gov.in/",
            "Connection": "keep-alive"
        }
        
        for url in fiu_urls:
            try:
                print(f"Scraping: {url}...")
                # Add headers to avoid 403 Forbidden
                loader = WebBaseLoader(url, header_template=headers)
                scraped = loader.load()
                # Check for error pages
                for doc in scraped:
                    if "forbidden" in doc.page_content.lower() or "access denied" in doc.page_content.lower():
                        print(f"Warning: Scraper blocked for {url}")
                    else:
                        documents.append(doc)
            except Exception as e:
                print(f"Could not load {url}: {e}")

        # Loading online PDF
        fiu_pdfs = ["https://fiuindia.gov.in/downloads/aml-cft-guidelines-for-vda-sps.pdf"]
        for pdf_url in fiu_pdfs:
            try:
                print(f"Loading online PDF: {pdf_url}...")
                # Verify it's actually a PDF before loading
                import requests
                r = requests.head(pdf_url, headers=headers, allow_redirects=True)
                if "application/pdf" not in r.headers.get("Content-Type", "").lower():
                    print(f"Skipping {pdf_url}: Not a valid PDF (Content-Type: {r.headers.get('Content-Type')})")
                    continue
                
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
        print("CRITICAL: No documents found. Falling back to system placeholder.")
        from langchain_core.documents import Document
        documents = [Document(page_content="Anti-Money Laundering (AML) system placeholder.", metadata={"source":"system"})]
        
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)
    
    print(f"Generating embeddings for {len(splits)} chunks...")
    vectorstore = InMemoryVectorStore(embeddings)
    
    # Safe batching
    batch_size = 5
    for i in range(0, len(splits), batch_size):
        batch = splits[i:i + batch_size]
        print(f"Indexing batch {i//batch_size + 1}...")
        try:
            vectorstore.add_documents(batch)
        except Exception as e:
            if "exhausted" in str(e).lower():
                print("Rate limit. Waiting 65s...")
                time.sleep(65)
                vectorstore.add_documents(batch)
            else: raise e
        time.sleep(4) 
    
    # 3. Cache only the picklable raw dictionary
    print(f"Persistence: Saving vector data to cache...")
    try:
        # Manually verify that only simple types are in the dict
        # InMemoryVectorStore.store is Dict[str, Dict[str, Any]]
        with open(VECTOR_CACHE_FILE, 'wb') as f:
            pickle.dump(dict(vectorstore.store), f)
    except Exception as e:
        print(f"Failed to cache vector data: {e}")
        
    return vectorstore
