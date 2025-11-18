"""
Configuration file for FAB Multi-Agent Financial Analysis System
"""

import os
from dotenv import load_dotenv

load_dotenv()

 
# API KEYS
 
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

 
# MODEL CONFIGURATION
 
# Primary model for complex reasoning (extraction, calculation)
PRIMARY_MODEL = "gpt-4o"  # or "gpt-4o-mini" for cost savings
PRIMARY_TEMPERATURE = 0

# Router/classifier model (can be cheaper)
ROUTER_MODEL = "gpt-4o-mini"
ROUTER_TEMPERATURE = 0

# RAG synthesis model
RAG_MODEL = "gpt-4o-mini"
RAG_TEMPERATURE = 0

 
# PINECONE CONFIGURATION
 
PINECONE_INDEX_NAME = "fab-financial-docs"
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT", "gcp-starter")  # e.g., "us-east-1-aws"
PINECONE_DIMENSION = 1536  # OpenAI text-embedding-3-small dimension

# Embedding model
EMBEDDING_MODEL = "text-embedding-3-small"  # OpenAI embedding model
# Alternative: "text-embedding-3-large" (3072 dimensions, better quality, higher cost)

 
# RETRIEVAL CONFIGURATION
 
TOP_K_RETRIEVAL = 5  # Number of chunks to retrieve
SIMILARITY_THRESHOLD = 0.7  # Minimum similarity score

 
# CHUNKING CONFIGURATION
 
CHUNK_SIZE = 1000  # Characters per chunk
CHUNK_OVERLAP = 200  # Overlap between chunks

 
# SYSTEM PATHS
 
DATA_DIR = "./data"
RAW_PDF_DIR = os.path.join(DATA_DIR, "raw_pdfs")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
LOGS_DIR = "./logs"

# Create directories if they don't exist
os.makedirs(RAW_PDF_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

 
# LOGGING CONFIGURATION
 
LOG_LEVEL = "INFO"
LOG_FILE = os.path.join(LOGS_DIR, "fab_agent.log")

 
# AGENT CONFIGURATION
 
MAX_ITERATIONS = 10  # Maximum iterations for agent loops
TOOL_TIMEOUT = 30  # Seconds before tool timeout

 
# QUERY CLASSIFICATION THRESHOLDS
 
CLASSIFICATION_CONFIDENCE_THRESHOLD = 0.8

 
# VALIDATION
 
def validate_config():
    """Validate that all required configuration is present"""
    required_vars = {
        "OPENAI_API_KEY": OPENAI_API_KEY,
        "PINECONE_API_KEY": PINECONE_API_KEY,
    }
    
    missing = [k for k, v in required_vars.items() if not v]
    
    if missing:
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing)}\n"
            "Please set them in your .env file"
        )
    
    print("Configuration validated successfully")

if __name__ == "__main__":
    validate_config()
