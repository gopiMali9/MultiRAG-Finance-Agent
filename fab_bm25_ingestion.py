"""
BM25 Index Ingestion for FAB Financial Documents
Reads PDFs from pdfs folder, extracts text, generates MiniLM embeddings, and saves locally
"""

import os
import re
import json
import pickle
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from fab_config import PROCESSED_DIR
from fab_ingestion import FABDocumentParser, FinancialDocumentChunker


class BM25IndexBuilder:
    """
    Build BM25 index and embeddings from PDF documents
    Reads PDFs, extracts text, generates MiniLM embeddings, and saves locally
    """
    
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize BM25 index builder
        
        Args:
            embedding_model: Sentence transformer model for embeddings (default: MiniLM)
        """
        # Initialize embedding model
        print(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dimension = self.embedding_model.get_sentence_embedding_dimension()
        print(f"Embedding model loaded (dimension: {self.embedding_dimension})")
        
        # Use existing parser and chunker from fab_ingestion
        self.parser = FABDocumentParser()
        self.chunker = FinancialDocumentChunker()
        
        # BM25 index storage
        self.bm25_index: Optional[BM25Okapi] = None
        self.doc_ids: List[str] = []
        self.doc_texts: List[str] = []
        self.doc_metadata: List[Dict] = []
        self.doc_embeddings: np.ndarray = None
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text for BM25"""
        # Simple tokenization: lowercase and split on word boundaries
        return re.findall(r'\b\w+\b', text.lower())
    
    def process_pdfs_from_folder(self, pdf_folder: str = "pdfs") -> List[Dict[str, Any]]:
        """
        Process all PDFs from a folder using existing parser and chunker
        
        Args:
            pdf_folder: Path to folder containing PDF files
        
        Returns:
            List of document dictionaries with text and metadata
        """
        pdf_folder_path = Path(pdf_folder)
        
        if not pdf_folder_path.exists():
            raise FileNotFoundError(f"PDF folder not found: {pdf_folder}")
        
        pdf_files = list(pdf_folder_path.glob("*.pdf"))
        
        if not pdf_files:
            print(f"No PDF files found in {pdf_folder}")
            return []
        
        print(f"\nFound {len(pdf_files)} PDF files in {pdf_folder}")
        
        all_documents = []
        
        # Process each PDF using existing parser
        for pdf_path in pdf_files:
            pages_data = self.parser.parse_pdf(str(pdf_path))
            
            # Chunk pages using existing chunker
            documents = self.chunker.chunk_documents(pages_data)
            
            # Convert LangChain Documents to dict format for BM25
            for doc in documents:
                all_documents.append({
                    'text': doc.page_content,
                    'metadata': doc.metadata
                })
        
        print(f"\nProcessed {len(all_documents)} document chunks from {len(pdf_files)} PDFs")
        return all_documents
    
    def build_bm25_index(self, pdf_folder: str = "pdfs"):
        """
        Build BM25 index and embeddings from PDFs
        
        Args:
            pdf_folder: Path to folder containing PDF files
        """
        # Process PDFs
        documents = self.process_pdfs_from_folder(pdf_folder)
        
        if not documents:
            print("Error: No documents available to build BM25 index")
            return
        
        print(f"\nBuilding BM25 index and generating embeddings from {len(documents)} documents...")
        
        # Extract texts and tokenize for BM25
        doc_texts = []
        doc_ids = []
        doc_metadata = []
        doc_texts_raw = []  # Store raw text for embeddings
        
        for idx, doc in enumerate(documents):
            text = doc.get('text', '')
            if not text or not text.strip():
                continue
            
            # Tokenize for BM25
            tokens = self._tokenize(text)
            if tokens:
                doc_texts.append(tokens)
                doc_ids.append(f"doc_{idx}")
                doc_metadata.append(doc.get('metadata', {}))
                doc_texts_raw.append(text)
        
        if not doc_texts:
            print("Error: No valid tokenized documents")
            return
        
        # Build BM25 index
        print("Building BM25 index...")
        self.bm25_index = BM25Okapi(doc_texts)
        self.doc_ids = doc_ids
        self.doc_texts = doc_texts_raw
        self.doc_metadata = doc_metadata
        
        print(f"BM25 index built successfully with {len(doc_texts)} documents")
        print(f"  - Vocabulary size: {len(self.bm25_index.idf)}")
        
        # Generate embeddings
        print(f"\nGenerating embeddings using {self.embedding_model.get_sentence_embedding_dimension()}-dimensional model...")
        embeddings = self.embedding_model.encode(
            doc_texts_raw,
            show_progress_bar=True,
            batch_size=32,
            convert_to_numpy=True
        )
        
        self.doc_embeddings = embeddings
        print(f"Generated embeddings: {embeddings.shape}")
    
    def save_index(self, output_dir: str = None):
        """
        Save BM25 index and embeddings to disk
        
        Args:
            output_dir: Directory to save index files (default: PROCESSED_DIR)
        
        Returns:
            Tuple of (index_file, metadata_file, embeddings_file)
        """
        if self.bm25_index is None:
            print("Error: No BM25 index to save. Build index first.")
            return None, None, None
        
        if self.doc_embeddings is None:
            print("Error: No embeddings to save. Build index first.")
            return None, None, None
        
        if output_dir is None:
            output_dir = PROCESSED_DIR
        
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save BM25 index
        index_file = os.path.join(output_dir, f"bm25_index_{timestamp}.pkl")
        with open(index_file, 'wb') as f:
            pickle.dump(self.bm25_index, f)
        print(f"Saved BM25 index to: {index_file}")
        
        # Save embeddings as numpy array
        embeddings_file = os.path.join(output_dir, f"embeddings_{timestamp}.npy")
        np.save(embeddings_file, self.doc_embeddings)
        print(f"Saved embeddings to: {embeddings_file} (shape: {self.doc_embeddings.shape})")
        
        # Save document IDs, texts, and metadata
        metadata_file = os.path.join(output_dir, f"bm25_metadata_{timestamp}.json")
        metadata_data = {
            'doc_ids': self.doc_ids,
            'doc_texts': self.doc_texts,
            'doc_metadata': self.doc_metadata,
            'created_at': timestamp,
            'total_documents': len(self.doc_ids),
            'embedding_dimension': self.embedding_dimension,
            'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2',
            'embeddings_file': os.path.basename(embeddings_file)
        }
        
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata_data, f, indent=2, ensure_ascii=False)
        print(f"Saved BM25 metadata to: {metadata_file}")
        
        return index_file, metadata_file, embeddings_file
    
    def load_index(self, index_file: str, metadata_file: str, embeddings_file: str = None):
        """
        Load BM25 index and embeddings from disk
        
        Args:
            index_file: Path to BM25 index pickle file
            metadata_file: Path to metadata JSON file
            embeddings_file: Path to embeddings numpy file (if None, tries to find from metadata)
        """
        print(f"Loading BM25 index from: {index_file}")
        
        # Load BM25 index
        with open(index_file, 'rb') as f:
            self.bm25_index = pickle.load(f)
        
        # Load metadata
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata_data = json.load(f)
        
        self.doc_ids = metadata_data['doc_ids']
        self.doc_texts = metadata_data['doc_texts']
        self.doc_metadata = metadata_data['doc_metadata']
        
        # Load embeddings
        if embeddings_file is None:
            embeddings_file = metadata_data.get('embeddings_file')
            if embeddings_file:
                embeddings_file = os.path.join(os.path.dirname(metadata_file), embeddings_file)
        
        if embeddings_file and os.path.exists(embeddings_file):
            self.doc_embeddings = np.load(embeddings_file)
            print(f"Loaded embeddings: {self.doc_embeddings.shape}")
        else:
            print("Warning: Embeddings file not found")
            self.doc_embeddings = None
        
        print(f"Loaded BM25 index with {len(self.doc_ids)} documents")
        print(f"  - Created at: {metadata_data.get('created_at', 'unknown')}")


 
# CLI
 

def main():
    """Main function to build and save BM25 index from PDFs"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Build BM25 index and embeddings from PDF documents")
    parser.add_argument(
        '--pdf-folder',
        type=str,
        default='pdfs',
        help='Path to folder containing PDF files (default: pdfs)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for index files (default: PROCESSED_DIR)'
    )
    parser.add_argument(
        '--embedding-model',
        type=str,
        default='sentence-transformers/all-MiniLM-L6-v2',
        help='Sentence transformer model for embeddings (default: all-MiniLM-L6-v2)'
    )
    parser.add_argument(
        '--load',
        type=str,
        nargs=2,
        metavar=('INDEX_FILE', 'METADATA_FILE'),
        help='Load existing index instead of building new one'
    )
    
    args = parser.parse_args()
    
    builder = BM25IndexBuilder(embedding_model=args.embedding_model)
    
    if args.load:
        # Load existing index
        builder.load_index(args.load[0], args.load[1])
    else:
        # Build new index from PDFs
        builder.build_bm25_index(pdf_folder=args.pdf_folder)
        
        # Save index and embeddings
        if builder.bm25_index:
            builder.save_index(output_dir=args.output_dir)
            print("\nBM25 index and embeddings ingestion complete!")


if __name__ == "__main__":
    main()

