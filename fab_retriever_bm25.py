"""
Hybrid Retriever for FAB Financial Documents - WITH BM25 FALLBACK
Combines dense vector search (Pinecone) with sparse BM25 search
Uses Reciprocal Rank Fusion (RRF) and optional cross-encoder reranking
Falls back to Pinecone-only when BM25 scores are too low
"""

from typing import List, Tuple, Dict, Any, Optional
import re
import json
import pickle
import os
import numpy as np

from pinecone import Pinecone
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    raise ImportError("rank_bm25 not installed. Install with: pip install rank-bm25")

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False
    print("Warning: sentence-transformers not installed. Cross-encoder reranking disabled.")

from fab_config import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_DIMENSION,
    EMBEDDING_MODEL,
    TOP_K_RETRIEVAL,
    SIMILARITY_THRESHOLD,
    PROCESSED_DIR
)


class HybridRetriever:
    """
    Hybrid retriever combining dense vector search (Pinecone) with sparse BM25 search
    Uses Reciprocal Rank Fusion (RRF) to combine results
    Optional cross-encoder reranking for improved precision
    Falls back to Pinecone-only when BM25 quality is insufficient
    """
    
    def __init__(
        self,
        bm25_index_file: Optional[str] = None,
        bm25_metadata_file: Optional[str] = None,
        use_reranking: bool = False,
        bm25_score_threshold: float = 1.0,  # NEW: Minimum avg BM25 score
        bm25_min_results: int = 3  # NEW: Minimum results needed from BM25
    ):
        """
        Initialize hybrid retriever
        
        Args:
            bm25_index_file: Path to BM25 index pickle file (if None, will try to find latest)
            bm25_metadata_file: Path to BM25 metadata JSON file (if None, will try to find latest)
            use_reranking: Enable cross-encoder reranking (default: False)
            bm25_score_threshold: Minimum average BM25 score to use hybrid mode (default: 1.0)
            bm25_min_results: Minimum number of results needed from BM25 (default: 3)
        """
        print("Initializing Hybrid Retriever...")
        
        # Initialize Pinecone
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.index = self.pc.Index(PINECONE_INDEX_NAME)
        print(f"Connected to Pinecone index: {PINECONE_INDEX_NAME}")
        
        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            dimensions=PINECONE_DIMENSION
        )
        print(f"OpenAI embeddings initialized: {EMBEDDING_MODEL}")
        
        # Load BM25 index
        if bm25_index_file and bm25_metadata_file:
            self._load_bm25_index(bm25_index_file, bm25_metadata_file)
        else:
            self._load_latest_bm25_index()
        
        # Cross-encoder for reranking
        self.cross_encoder = None
        self.use_reranking = use_reranking and CROSS_ENCODER_AVAILABLE
        
        # NEW: BM25 fallback thresholds
        self.bm25_score_threshold = bm25_score_threshold
        self.bm25_min_results = bm25_min_results
        
        if self.use_reranking:
            try:
                print("Loading cross-encoder for reranking...")
                self.cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
                print("Cross-encoder loaded for reranking")
            except Exception as e:
                print(f"Warning: Could not load cross-encoder: {e}")
                self.use_reranking = False
    
    def _load_latest_bm25_index(self):
        """Load the most recent BM25 index from PROCESSED_DIR"""
        if not os.path.exists(PROCESSED_DIR):
            raise FileNotFoundError(
                f"BM25 index directory not found: {PROCESSED_DIR}\n"
                "Please run fab_bm25_ingestion.py first to build the index."
            )
        
        # Find latest index files
        index_files = sorted(
            [f for f in os.listdir(PROCESSED_DIR) if f.startswith('bm25_index_') and f.endswith('.pkl')],
            reverse=True
        )
        metadata_files = sorted(
            [f for f in os.listdir(PROCESSED_DIR) if f.startswith('bm25_metadata_') and f.endswith('.json')],
            reverse=True
        )
        
        if not index_files or not metadata_files:
            raise FileNotFoundError(
                f"No BM25 index files found in {PROCESSED_DIR}\n"
                "Please run fab_bm25_ingestion.py first to build the index."
            )
        
        # Use latest files
        index_file = os.path.join(PROCESSED_DIR, index_files[0])
        metadata_file = os.path.join(PROCESSED_DIR, metadata_files[0])
        
        # Try to find corresponding embeddings file
        index_timestamp = index_files[0].replace('bm25_index_', '').replace('.pkl', '')
        embeddings_file = os.path.join(PROCESSED_DIR, f"embeddings_{index_timestamp}.npy")
        if not os.path.exists(embeddings_file):
            embeddings_file = None
        
        self._load_bm25_index(index_file, metadata_file, embeddings_file)
    
    def _load_bm25_index(self, index_file: str, metadata_file: str, embeddings_file: str = None):
        """Load BM25 index and embeddings from files"""
        print(f"\nLoading BM25 index from: {os.path.basename(index_file)}")
        
        # Load BM25 index
        with open(index_file, 'rb') as f:
            self.bm25_index = pickle.load(f)
        
        # Load metadata
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata_data = json.load(f)
        
        self.bm25_doc_ids = metadata_data['doc_ids']
        self.bm25_doc_texts = metadata_data['doc_texts']
        self.bm25_doc_metadata = metadata_data['doc_metadata']
        
        # Load embeddings if available
        if embeddings_file is None:
            embeddings_filename = metadata_data.get('embeddings_file')
            if embeddings_filename:
                embeddings_file = os.path.join(os.path.dirname(metadata_file), embeddings_filename)
        
        if embeddings_file and os.path.exists(embeddings_file):
            self.bm25_embeddings = np.load(embeddings_file)
            print(f"Loaded embeddings: {self.bm25_embeddings.shape}")
        else:
            self.bm25_embeddings = None
            print("Note: Embeddings not loaded (will use Pinecone only for dense search)")
        
        print(f"BM25 index loaded with {len(self.bm25_doc_ids)} documents")
        print(f"  Vocabulary size: {len(self.bm25_index.idf)}")
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text for BM25"""
        return re.findall(r'\b\w+\b', text.lower())
    
    def _get_dense_results(self, query: str, top_k: int, filters: Optional[Dict] = None) -> List[Dict]:
        """
        Get dense vector search results from Pinecone
        
        Args:
            query: Search query
            top_k: Number of results
            filters: Optional metadata filters
        
        Returns:
            List of result dictionaries with id, score, text, and metadata
        """
        query_vector = self.embeddings.embed_query(query)
        
        query_kwargs = {
            "vector": query_vector,
            "top_k": top_k,
            "include_metadata": True
        }
        
        if filters:
            query_kwargs["filter"] = filters
        
        results = self.index.query(**query_kwargs)
        
        dense_results = []
        for match in results.get('matches', []):
            result = {
                'id': match.get('id', ''),
                'score': float(match.get('score', 0.0)),
                'metadata': match.get('metadata', {}),
                'text': match.get('metadata', {}).get('text', '')
            }
            dense_results.append(result)
        
        return dense_results
    
    def _bm25_search(self, query: str, top_k: int) -> List[Tuple[int, float, str, Dict]]:
        """
        Perform BM25 sparse search
        
        Args:
            query: Search query
            top_k: Number of results to return
        
        Returns:
            List of (index, score, text, metadata) tuples
        """
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []
        
        scores = self.bm25_index.get_scores(query_tokens)
        
        # Get top_k results with indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include results with positive scores
                results.append((
                    int(idx),
                    float(scores[idx]),
                    self.bm25_doc_texts[idx],
                    self.bm25_doc_metadata[idx]
                ))
        
        return results
    
    def _evaluate_bm25_quality(self, sparse_results: List[Tuple[int, float, str, Dict]]) -> Dict[str, Any]:
        """
        Evaluate the quality of BM25 results
        
        Args:
            sparse_results: List of (idx, score, text, metadata) tuples from BM25
        
        Returns:
            Dictionary with quality metrics and decision
        """
        if not sparse_results:
            return {
                'use_bm25': False,
                'reason': 'No BM25 results found',
                'num_results': 0,
                'avg_score': 0.0,
                'max_score': 0.0
            }
        
        scores = [score for _, score, _, _ in sparse_results]
        num_results = len(sparse_results)
        avg_score = np.mean(scores)
        max_score = max(scores)
        
        # Decision logic
        use_bm25 = True
        reasons = []
        
        if num_results < self.bm25_min_results:
            use_bm25 = False
            reasons.append(f'Insufficient results ({num_results} < {self.bm25_min_results})')
        
        if avg_score < self.bm25_score_threshold:
            use_bm25 = False
            reasons.append(f'Low average score ({avg_score:.2f} < {self.bm25_score_threshold})')
        
        reason = '; '.join(reasons) if reasons else 'BM25 quality acceptable'
        
        return {
            'use_bm25': use_bm25,
            'reason': reason,
            'num_results': num_results,
            'avg_score': float(avg_score),
            'max_score': float(max_score)
        }
    
    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Dict],
        sparse_results: List[Tuple[int, float, str, Dict]],
        k: int = 60
    ) -> List[Dict]:
        """
        Combine dense and sparse results using Reciprocal Rank Fusion (RRF)
        
        Key fix: Uses content-based deduplication instead of ID matching
        
        Args:
            dense_results: List of dense search results
            sparse_results: List of (idx, score, text, metadata) tuples from BM25
            k: RRF constant (default: 60)
        
        Returns:
            List of fused result dictionaries sorted by RRF score
        """
        # Store all unique documents by content hash
        doc_store = {}  # content_hash -> full document info
        rrf_scores = {}  # content_hash -> RRF score
        
        def get_content_hash(text: str) -> str:
            """Create a simple hash from first 200 chars of text"""
            return text.strip()[:200]
        
        # Process dense results (from Pinecone)
        for rank, result in enumerate(dense_results, 1):
            text = result.get('text', '')
            if not text:
                continue
            
            content_hash = get_content_hash(text)
            
            # Add RRF score
            rrf_scores[content_hash] = rrf_scores.get(content_hash, 0.0) + (1.0 / (k + rank))
            
            # Store document if not already present
            if content_hash not in doc_store:
                doc_store[content_hash] = {
                    'text': text,
                    'metadata': result.get('metadata', {}),
                    'pinecone_id': result.get('id', ''),
                    'pinecone_score': result.get('score', 0.0),
                    'sources': ['pinecone']
                }
            else:
                doc_store[content_hash]['sources'].append('pinecone')
        
        # Process sparse results (from BM25)
        for rank, (idx, bm25_score, text, metadata) in enumerate(sparse_results, 1):
            if not text:
                continue
            
            content_hash = get_content_hash(text)
            
            # Add RRF score
            rrf_scores[content_hash] = rrf_scores.get(content_hash, 0.0) + (1.0 / (k + rank))
            
            # Store document if not already present
            if content_hash not in doc_store:
                doc_store[content_hash] = {
                    'text': text,
                    'metadata': metadata,
                    'bm25_idx': idx,
                    'bm25_score': bm25_score,
                    'sources': ['bm25']
                }
            else:
                # Document found in both - merge information
                doc_store[content_hash]['bm25_idx'] = idx
                doc_store[content_hash]['bm25_score'] = bm25_score
                if 'bm25' not in doc_store[content_hash]['sources']:
                    doc_store[content_hash]['sources'].append('bm25')
        
        # Combine and sort by RRF score
        fused_results = []
        for content_hash, rrf_score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
            doc_info = doc_store[content_hash]
            
            fused_results.append({
                'text': doc_info['text'],
                'metadata': doc_info['metadata'],
                'rrf_score': rrf_score,
                'pinecone_score': doc_info.get('pinecone_score', 0.0),
                'bm25_score': doc_info.get('bm25_score', 0.0),
                'sources': doc_info['sources'],
                'id': doc_info.get('pinecone_id', f"bm25_{doc_info.get('bm25_idx', 'unknown')}")
            })
        
        return fused_results
    
    def _cross_encode_rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_k: int
    ) -> List[Dict]:
        """
        Rerank candidates using cross-encoder
        
        Args:
            query: Search query
            candidates: List of candidate documents
            top_k: Number of results to return
        
        Returns:
            Reranked list of documents
        """
        if not self.use_reranking or self.cross_encoder is None or not candidates:
            return candidates[:top_k]
        
        try:
            # Prepare query-document pairs
            texts = [c.get('text', '') for c in candidates]
            valid_indices = [i for i, text in enumerate(texts) if text.strip()]
            
            if not valid_indices:
                return candidates[:top_k]
            
            valid_texts = [texts[i] for i in valid_indices]
            valid_candidates = [candidates[i] for i in valid_indices]
            
            # Score with cross-encoder
            pairs = [[query, text] for text in valid_texts]
            ce_scores = self.cross_encoder.predict(pairs)
            
            # Combine cross-encoder scores with RRF scores
            final_results = []
            for candidate, ce_score in zip(valid_candidates, ce_scores):
                rrf_score = candidate.get('rrf_score', 0.0)
                
                # Weighted combination: 60% cross-encoder, 40% RRF
                final_score = 0.6 * float(ce_score) + 0.4 * rrf_score
                
                candidate['final_score'] = final_score
                candidate['ce_score'] = float(ce_score)
                final_results.append(candidate)
            
            # Sort by final score
            final_results.sort(key=lambda x: x['final_score'], reverse=True)
            
            return final_results[:top_k]
        
        except Exception as e:
            print(f"Warning: Cross-encoder reranking failed: {e}")
            return candidates[:top_k]
    
    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K_RETRIEVAL,
        filters: Optional[Dict[str, Any]] = None,
        use_hybrid: bool = True
    ) -> List[Document]:
        """
        Hybrid retrieval combining dense and sparse search with RRF
        Automatically falls back to Pinecone-only if BM25 quality is insufficient
        
        Args:
            query: Search query
            top_k: Number of documents to retrieve
            filters: Optional metadata filters for Pinecone
            use_hybrid: If False, use only dense search (default: True)
        
        Returns:
            List of retrieved LangChain Document objects
        """
        if not use_hybrid:
            # Dense-only retrieval (explicitly requested)
            print("\n[Dense-only Retrieval] (explicitly requested)")
            dense_results = self._get_dense_results(query, top_k, filters)
            return self._convert_to_documents(dense_results)
        
        # Get results from both retrievers
        # Retrieve more candidates for fusion
        dense_results = self._get_dense_results(query, top_k * 2, filters)
        sparse_results = self._bm25_search(query, top_k)
        
        print(f"\n[Hybrid Retrieval] Query: {query[:60]}...")
        print(f"  Dense (Pinecone): {len(dense_results)} results")
        print(f"  Sparse (BM25): {len(sparse_results)} results")
        
        # Handle edge cases
        if not dense_results and not sparse_results:
            print("  ⚠ No results found")
            return []
        
        if not dense_results:
            print("  → Using sparse results only")
            sparse_docs = [
                {
                    'text': text,
                    'metadata': metadata,
                    'rrf_score': score,
                    'sources': ['bm25']
                }
                for idx, score, text, metadata in sparse_results
            ]
            return self._convert_to_documents(sparse_docs[:top_k])
        
        # NEW: Evaluate BM25 quality and decide whether to use it
        bm25_quality = self._evaluate_bm25_quality(sparse_results)
        
        if not bm25_quality['use_bm25']:
            # Fall back to Pinecone-only
            print(f"  ⚠ BM25 quality insufficient: {bm25_quality['reason']}")
            print(f"    - Num results: {bm25_quality['num_results']}")
            print(f"    - Avg score: {bm25_quality['avg_score']:.2f}")
            print(f"    - Max score: {bm25_quality['max_score']:.2f}")
            print(f"  → Falling back to Pinecone-only retrieval")
            
            documents = self._convert_to_documents(dense_results[:top_k])
            print(f"  Returning {len(documents)} documents (Pinecone-only)\n")
            return documents
        
        # BM25 quality is good, proceed with hybrid
        print(f"  BM25 quality good: {bm25_quality['num_results']} results, "
              f"avg score: {bm25_quality['avg_score']:.2f}")
        
        # Reciprocal Rank Fusion
        print("  → Applying Reciprocal Rank Fusion...")
        fused_results = self._reciprocal_rank_fusion(dense_results, sparse_results, k=60)
        print(f"  → Fused: {len(fused_results)} unique documents")
        
        # Show source distribution
        both_sources = sum(1 for r in fused_results if len(r.get('sources', [])) > 1)
        print(f"  → Found in both sources: {both_sources} documents")
        
        # Cross-encoder reranking (optional)
        # if self.use_reranking:
        #     print("  → Applying cross-encoder reranking...")
        #     reranked = self._cross_encode_rerank(query, fused_results[:top_k*2], top_k)
        #     final_results = reranked
        # else:
        # final_results = fused_results
        
        # Convert to LangChain Documents
        documents = self._convert_to_documents(fused_results)
        # documents = self._convert_to_documents(final_results)
        
        print(f"  Returning {len(documents)} documents (Hybrid)\n")
        
        return documents
    
    def _convert_to_documents(self, results: List[Dict]) -> List[Document]:
        """Convert result dictionaries to LangChain Documents"""
        documents = []
        
        for result in results:
            text = result.get('text', '')
            if not text:
                continue
            
            metadata = result.get('metadata', {})
            
            # Add retrieval scores to metadata
            metadata['rrf_score'] = result.get('rrf_score', 0.0)
            metadata['pinecone_score'] = result.get('pinecone_score', 0.0)
            metadata['bm25_score'] = result.get('bm25_score', 0.0)
            metadata['sources'] = ','.join(result.get('sources', []))
            
            if 'ce_score' in result:
                metadata['ce_score'] = result['ce_score']
            if 'final_score' in result:
                metadata['final_score'] = result['final_score']
            
            doc = Document(
                page_content=text,
                metadata=metadata
            )
            documents.append(doc)
        
        return documents
    
    def smart_retrieve(
        self,
        query: str,
        k: int = TOP_K_RETRIEVAL,
        use_hybrid: bool = True
    ) -> List[Document]:
        """
        Intelligent retrieval with automatic temporal filtering
        
        Args:
            query: User query
            k: Number of documents to retrieve
            use_hybrid: Whether to use hybrid search (default: True)
        
        Returns:
            List of retrieved documents
        """
        # Extract temporal information
        temporal_info = self.extract_temporal_info(query)
        
        filters = None
        if temporal_info['quarters']:
            # For multiple quarters, we'll retrieve separately and combine
            # This is a simplified approach - you might want to use OR filters
            print(f"Detected quarters: {temporal_info['quarters']}")
            all_docs = []
            for quarter in temporal_info['quarters']:
                filters = {"quarter": quarter}
                docs = self.retrieve(query, top_k=k, 
                                   filters=filters, use_hybrid=use_hybrid)
                all_docs.extend(docs)
            return all_docs
        elif temporal_info['years']:
            print(f"Detected years: {temporal_info['years']}")
            # Similar approach for years
            all_docs = []
            for year in temporal_info['years']:
                filters = {"year": year}
                docs = self.retrieve(query, top_k=k,
                                   filters=filters, use_hybrid=use_hybrid)
                all_docs.extend(docs)
            return all_docs
        
        # Standard hybrid retrieval
        return self.retrieve(query, top_k=k, filters=filters, use_hybrid=use_hybrid)
    
    @staticmethod
    def extract_temporal_info(query: str) -> Dict[str, List]:
        """Extract quarter and year information from query"""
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


 
# UTILITY FUNCTIONS
 

def format_retrieved_docs(docs: List[Document], include_metadata: bool = True) -> str:
    """Format retrieved documents for LLM context"""
    formatted = []
    
    for i, doc in enumerate(docs, 1):
        doc_text = f"Document {i}:\n{doc.page_content}\n"
        
        if include_metadata and doc.metadata:
            # Show key metadata
            key_metadata = {
                'quarter': doc.metadata.get('quarter'),
                'section': doc.metadata.get('section'),
                'page': doc.metadata.get('page'),
                'sources': doc.metadata.get('sources'),
                'rrf_score': doc.metadata.get('rrf_score')
            }
            # Filter out None values
            key_metadata = {k: v for k, v in key_metadata.items() if v is not None}
            
            if key_metadata:
                metadata_str = "\n".join([f"  - {k}: {v}" for k, v in key_metadata.items()])
                doc_text += f"Metadata:\n{metadata_str}\n"
        
        formatted.append(doc_text)
    
    return "\n".join(formatted)


def create_citation(doc: Document) -> str:
    """Create a citation string from document metadata"""
    metadata = doc.metadata
    citation_parts = []
    
    if 'quarter' in metadata:
        citation_parts.append(f"Quarter: {metadata['quarter']}")
    if 'document_type' in metadata:
        citation_parts.append(f"Type: {metadata['document_type']}")
    if 'section' in metadata:
        citation_parts.append(f"Section: {metadata['section']}")
    if 'page' in metadata:
        citation_parts.append(f"Page: {metadata['page']}")
    if 'sources' in metadata:
        citation_parts.append(f"Retrieved via: {metadata['sources']}")
    
    return "[" + ", ".join(citation_parts) + "]"


 
# TESTING
 

if __name__ == "__main__":
    print("\n" + "="*80)
    print("Testing Hybrid Retriever with BM25 Fallback")
    print("="*80)
    
    # Initialize retriever with custom thresholds
    retriever = HybridRetriever(
        use_reranking=False,
        bm25_score_threshold=1.5,  # Adjust based on your data
        bm25_min_results=3
    )
    
    # Test queries
    test_queries = [
        "What was FAB's net profit in Q3 2024?",
        # "Calculate ROE for Q2 2024",
        # "What are the main risk factors?",
        # "xyz123 nonsense query"  # Should trigger fallback
    ]
    
    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Test Query: {query}")
        print(f"{'='*80}")
        
        # Test hybrid retrieval with automatic fallback
        docs = retriever.smart_retrieve(query, k=5, use_hybrid=True)
        
        print(f"\nRetrieved {len(docs)} documents:")
        for i, doc in enumerate(docs, 1):
            print(f"\n{i}. {doc.page_content[:150]}...")
            print(f"   Citation: {create_citation(doc)}")
            print(f"   RRF Score: {doc.metadata.get('rrf_score', 0):.4f}")
            print(f"   Sources: {doc.metadata.get('sources', 'unknown')}")
