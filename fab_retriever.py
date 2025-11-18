"""
Pinecone-based retriever for FAB financial documents
"""

from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from typing import List, Optional, Dict, Any
import re
from datetime import datetime

from fab_config import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_ENVIRONMENT,
    PINECONE_DIMENSION,
    EMBEDDING_MODEL,
    TOP_K_RETRIEVAL,
    SIMILARITY_THRESHOLD
)


class FABDocumentRetriever:
    """
    Enhanced retriever with temporal filtering and metadata support
    """
    
    def __init__(self):
        """Initialize Pinecone client and embeddings"""
        # Initialize Pinecone
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        
        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            dimensions=PINECONE_DIMENSION
        )
        
        # Initialize or connect to index
        self._initialize_index()
        
        # Create vectorstore
        self.vectorstore = PineconeVectorStore(
            index=self.index,
            embedding=self.embeddings,
            text_key="text",
            namespace=""  # Default namespace
        )
    
    def _initialize_index(self):
        """Initialize Pinecone index if it doesn't exist"""
        try:
            # Get list of existing indexes
            existing_indexes = self.pc.list_indexes()
            # Handle both list of strings and list of objects
            if not existing_indexes:
                index_names = []
            elif isinstance(existing_indexes[0], str):
                index_names = existing_indexes
            else:
                index_names = [index.name for index in existing_indexes]
        except Exception as e:
            print(f"Warning: Could not list indexes: {e}")
            index_names = []
        
        if PINECONE_INDEX_NAME not in index_names:
            print(f"Creating new Pinecone index: {PINECONE_INDEX_NAME}")
            try:
                self.pc.create_index(
                    name=PINECONE_INDEX_NAME,
                    dimension=PINECONE_DIMENSION,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1"
                    )
                )
                print(f"Index created: {PINECONE_INDEX_NAME}")
            except Exception as e:
                print(f"Error creating index: {e}")
                print(f"Attempting to connect to existing index...")
        else:
            print(f"Connected to existing index: {PINECONE_INDEX_NAME}")
        
        self.index = self.pc.Index(PINECONE_INDEX_NAME)
    
    def retrieve(
        self, 
        query: str, 
        k: int = TOP_K_RETRIEVAL,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Basic retrieval without filters
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            filters: Optional metadata filters
        
        Returns:
            List of retrieved documents
        """
        if filters:
            retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": k, "filter": filters}
            )
        else:
            retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": k}
            )
        
        docs = retriever.invoke(query)
        
        # Filter by similarity threshold if using similarity search
        filtered_docs = [
            doc for doc in docs 
            if not hasattr(doc, 'metadata') or 
            doc.metadata.get('score', 1.0) >= SIMILARITY_THRESHOLD
        ]
        
        return filtered_docs
    
    def retrieve_temporal(
        self,
        query: str,
        quarters: Optional[List[str]] = None,
        years: Optional[List[int]] = None,
        k: int = TOP_K_RETRIEVAL
    ) -> List[Document]:
        """
        Retrieve documents from specific time periods
        
        Args:
            query: Search query
            quarters: List of quarters (e.g., ['Q1_2024', 'Q2_2024'])
            years: List of years (e.g., [2023, 2024])
            k: Number of documents per time period
        
        Returns:
            List of retrieved documents
        """
        all_docs = []
        
        if quarters:
            for quarter in quarters:
                filters = {"quarter": quarter}
                docs = self.retrieve(query, k=k, filters=filters)
                all_docs.extend(docs)
        
        elif years:
            for year in years:
                filters = {"year": year}
                docs = self.retrieve(query, k=k, filters=filters)
                all_docs.extend(docs)
        
        else:
            # No temporal filter, return regular retrieval
            all_docs = self.retrieve(query, k=k)
        
        return all_docs
    
    def retrieve_by_section(
        self,
        query: str,
        sections: List[str],
        k: int = TOP_K_RETRIEVAL
    ) -> List[Document]:
        """
        Retrieve documents from specific financial statement sections
        
        Args:
            query: Search query
            sections: List of section names (e.g., ['income_statement', 'balance_sheet'])
            k: Number of documents to retrieve
        
        Returns:
            List of retrieved documents
        """
        all_docs = []
        
        for section in sections:
            filters = {"section": section}
            docs = self.retrieve(query, k=k, filters=filters)
            all_docs.extend(docs)
        
        return all_docs
    
    def retrieve_by_document_type(
        self,
        query: str,
        doc_types: List[str],
        k: int = TOP_K_RETRIEVAL
    ) -> List[Document]:
        """
        Retrieve documents by type
        
        Args:
            query: Search query
            doc_types: List of document types 
                      (e.g., ['financial_statement', 'earnings_presentation', 'results_call'])
            k: Number of documents to retrieve
        
        Returns:
            List of retrieved documents
        """
        all_docs = []
        
        for doc_type in doc_types:
            filters = {"document_type": doc_type}
            docs = self.retrieve(query, k=k, filters=filters)
            all_docs.extend(docs)
        
        return all_docs
    
    def retrieve_multi_hop(
        self,
        queries: List[str],
        k: int = TOP_K_RETRIEVAL
    ) -> Dict[str, List[Document]]:
        """
        Execute multiple retrieval queries for multi-hop reasoning
        
        Args:
            queries: List of search queries
            k: Number of documents per query
        
        Returns:
            Dictionary mapping queries to retrieved documents
        """
        results = {}
        
        for query in queries:
            docs = self.retrieve(query, k=k)
            results[query] = docs
        
        return results
    
    @staticmethod
    def extract_temporal_info(query: str) -> Dict[str, List[str]]:
        """
        Extract quarter and year information from query text
        
        Args:
            query: User query
        
        Returns:
            Dictionary with 'quarters' and 'years' lists
        """
        # Pattern for quarters: Q1 2024, Q1-2024, Q1_2024
        quarter_pattern = r'Q([1-4])[\s\-_]?(\d{4})'
        quarters = re.findall(quarter_pattern, query, re.IGNORECASE)
        quarters_formatted = [f"Q{q}_{y}" for q, y in quarters]
        
        # Pattern for years: 2022, 2023, 2024
        year_pattern = r'\b(20\d{2})\b'
        years = re.findall(year_pattern, query)
        years = [int(y) for y in years]
        
        return {
            'quarters': quarters_formatted,
            'years': years
        }
    
    def smart_retrieve(
        self,
        query: str,
        k: int = TOP_K_RETRIEVAL
    ) -> List[Document]:
        """
        Intelligent retrieval that automatically detects temporal filters
        
        Args:
            query: User query
            k: Number of documents to retrieve
        
        Returns:
            List of retrieved documents
        """
        # Extract temporal information
        temporal_info = self.extract_temporal_info(query)
        
        # Retrieve with temporal filters if detected
        if temporal_info['quarters']:
            print(f"Detected quarters: {temporal_info['quarters']}")
            return self.retrieve_temporal(
                query, 
                quarters=temporal_info['quarters'], 
                k=k
            )
        elif temporal_info['years']:
            print(f"Detected years: {temporal_info['years']}")
            return self.retrieve_temporal(
                query, 
                years=temporal_info['years'], 
                k=k
            )
        else:
            # Standard retrieval
            return self.retrieve(query, k=k)
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the Pinecone index"""
        stats = self.index.describe_index_stats()
        return {
            "total_vectors": stats.total_vector_count,
            "dimension": stats.dimension,
            "index_fullness": stats.index_fullness,
            "namespaces": stats.namespaces
        }


 
# UTILITY FUNCTIONS
 

def format_retrieved_docs(docs: List[Document], include_metadata: bool = True) -> str:
    """
    Format retrieved documents for LLM context
    
    Args:
        docs: List of retrieved documents
        include_metadata: Whether to include metadata in output
    
    Returns:
        Formatted string of documents
    """
    formatted = []
    
    for i, doc in enumerate(docs, 1):
        doc_text = f"Document {i}:\n{doc.page_content}\n"
        
        if include_metadata and doc.metadata:
            metadata_str = "\n".join([
                f"  - {k}: {v}" 
                for k, v in doc.metadata.items()
            ])
            doc_text += f"Metadata:\n{metadata_str}\n"
        
        formatted.append(doc_text)
    
    return "\n".join(formatted)


def create_citation(doc: Document) -> str:
    """
    Create a citation string from document metadata
    
    Args:
        doc: Document with metadata
    
    Returns:
        Citation string
    """
    metadata = doc.metadata
    
    citation_parts = []
    
    if 'quarter' in metadata:
        citation_parts.append(f"Quarter: {metadata['quarter']}")
    
    if 'document_type' in metadata:
        citation_parts.append(f"Source: {metadata['document_type']}")
    
    if 'section' in metadata:
        citation_parts.append(f"Section: {metadata['section']}")
    
    if 'page' in metadata:
        citation_parts.append(f"Page: {metadata['page']}")
    
    return "[" + ", ".join(citation_parts) + "]"


 
# TESTING
 

if __name__ == "__main__":
    # Test retriever
    retriever = FABDocumentRetriever()
    
    # Get index stats
    stats = retriever.get_index_stats()
    print(f"\nIndex Statistics:")
    print(f"Total vectors: {stats['total_vectors']}")
    print(f"Dimension: {stats['dimension']}")
    
    # Test query
    test_query = "What was FAB's net profit in Q3 2024?"
    docs = retriever.smart_retrieve(test_query, k=3)
    
    print(f"\nTest Query: {test_query}")
    print(f"Retrieved {len(docs)} documents")
    
    if docs:
        print("\nFirst document:")
        print(docs[0].page_content[:500])
        print(f"\nCitation: {create_citation(docs[0])}")
