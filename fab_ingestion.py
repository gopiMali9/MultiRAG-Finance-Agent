"""
Data Ingestion Pipeline for FAB Financial Documents
Handles PDF parsing, chunking, and Pinecone indexing
"""

import os
import re
from typing import List, Dict, Any, Optional
from pathlib import Path
import json
from datetime import datetime

import pymupdf  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone

from fab_config import (
    RAW_PDF_DIR,
    PROCESSED_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    EMBEDDING_MODEL,
    PINECONE_DIMENSION
)


 
# PDF PARSING
 

class FABDocumentParser:
    """
    Parse FAB financial PDF documents with metadata extraction
    """
    
    def __init__(self):
        """Initialize parser"""
        self.supported_extensions = ['.pdf']
    
    def extract_metadata_from_filename(self, filename: str) -> Dict[str, Any]:
        """
        Extract metadata from filename
        
        Expected formats:
        - FAB_Q3_2024_Financial_Statement.pdf
        - FAB_Q2_2024_Earnings_Presentation.pdf
        - FAB_Annual_Report_2023.pdf
        """
        metadata = {
            'filename': filename,
            'bank': 'FAB'
        }
        
        # Extract quarter (Q1, Q2, Q3, Q4)
        quarter_match = re.search(r'Q([1-4])', filename, re.IGNORECASE)
        if quarter_match:
            metadata['quarter_num'] = int(quarter_match.group(1))
        
        # Extract year
        year_match = re.search(r'(20\d{2})', filename)
        if year_match:
            metadata['year'] = int(year_match.group(1))
        
        # Combine quarter and year
        if 'quarter_num' in metadata and 'year' in metadata:
            metadata['quarter'] = f"Q{metadata['quarter_num']}_{metadata['year']}"
        
        # Determine document type
        filename_lower = filename.lower()
        if 'financial' in filename_lower or 'statement' in filename_lower:
            metadata['document_type'] = 'financial_statement'
        elif 'earnings' in filename_lower or 'presentation' in filename_lower:
            metadata['document_type'] = 'earnings_presentation'
        elif 'results' in filename_lower or 'call' in filename_lower:
            metadata['document_type'] = 'results_call'
        elif 'annual' in filename_lower:
            metadata['document_type'] = 'annual_report'
        else:
            metadata['document_type'] = 'other'
        
        return metadata
    
    def identify_section(self, text: str, page_num: int) -> str:
        """
        Identify which section of financial statement this text belongs to
        """
        text_lower = text.lower()
        
        # Check for various sections
        if any(term in text_lower for term in ['income statement', 'statement of income', 'profit and loss']):
            return 'income_statement'
        elif any(term in text_lower for term in ['balance sheet', 'statement of financial position']):
            return 'balance_sheet'
        elif any(term in text_lower for term in ['cash flow', 'statement of cash flows']):
            return 'cash_flow_statement'
        elif any(term in text_lower for term in ['equity', 'shareholders equity', 'statement of changes']):
            return 'equity_statement'
        elif any(term in text_lower for term in ['risk', 'risk factors', 'risk management']):
            return 'risk_factors'
        elif any(term in text_lower for term in ['management discussion', 'md&a', 'managements discussion']):
            return 'management_discussion'
        elif any(term in text_lower for term in ['notes to', 'financial statements notes']):
            return 'notes'
        elif any(term in text_lower for term in ['key metrics', 'key performance', 'highlights']):
            return 'key_metrics'
        else:
            return 'other'
    
    def parse_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Parse PDF and extract text with metadata
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            List of dictionaries with text and metadata
        """
        print(f"Parsing: {pdf_path}")
        
        filename = os.path.basename(pdf_path)
        doc_metadata = self.extract_metadata_from_filename(filename)
        
        pages_data = []
        
        try:
            doc = pymupdf.open(pdf_path)
            
            for page_num, page in enumerate(doc, start=1):
                # Extract text
                text = page.get_text()
                
                if not text.strip():
                    continue
                
                # Identify section
                section = self.identify_section(text, page_num)
                
                # Check if page contains tables
                has_table = self._contains_table(text)
                
                page_data = {
                    'text': text,
                    'page': page_num,
                    'section': section,
                    'has_table': has_table,
                    **doc_metadata
                }
                
                pages_data.append(page_data)
            
            doc.close()
            
            print(f"  Extracted {len(pages_data)} pages")
            
        except Exception as e:
            print(f"  ✗ Error parsing {filename}: {e}")
        
        return pages_data
    
    def _contains_table(self, text: str) -> bool:
        """
        Simple heuristic to detect if text contains a table
        """
        # Look for multiple aligned numbers
        lines = text.split('\n')
        numeric_lines = sum(1 for line in lines if re.search(r'\d+[,\d]*\.?\d*', line))
        
        return numeric_lines > 5


 
# CHUNKING STRATEGY
 

class FinancialDocumentChunker:
    """
    Intelligent chunking for financial documents
    """
    
    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        """
        Initialize chunker
        
        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def chunk_documents(self, pages_data: List[Dict[str, Any]]) -> List[Document]:
        """
        Chunk documents with metadata preservation
        
        Args:
            pages_data: List of page data dictionaries
        
        Returns:
            List of LangChain Document objects
        """
        documents = []
        
        for page_data in pages_data:
            text = page_data['text']
            
            # Create base metadata
            base_metadata = {k: v for k, v in page_data.items() if k != 'text'}
            
            # Split text into chunks
            chunks = self.splitter.split_text(text)
            
            for i, chunk in enumerate(chunks):
                # Add chunk-specific metadata
                chunk_metadata = {
                    **base_metadata,
                    'chunk_id': i,
                    'total_chunks': len(chunks)
                }
                
                doc = Document(
                    page_content=chunk,
                    metadata=chunk_metadata
                )
                
                documents.append(doc)
        
        return documents
    
    def chunk_by_section(self, pages_data: List[Dict[str, Any]]) -> List[Document]:
        """
        Alternative: Chunk by keeping entire sections together
        """
        # Group pages by section
        sections = {}
        for page_data in pages_data:
            section = page_data['section']
            if section not in sections:
                sections[section] = []
            sections[section].append(page_data)
        
        documents = []
        
        for section_name, section_pages in sections.items():
            # Combine all text from section
            combined_text = "\n\n".join([p['text'] for p in section_pages])
            
            # Use metadata from first page
            base_metadata = {k: v for k, v in section_pages[0].items() if k != 'text'}
            base_metadata['section'] = section_name
            base_metadata['pages'] = [p['page'] for p in section_pages]
            
            # If section is small enough, keep as one chunk
            if len(combined_text) <= self.chunk_size * 2:
                doc = Document(
                    page_content=combined_text,
                    metadata=base_metadata
                )
                documents.append(doc)
            else:
                # Split large sections
                chunks = self.splitter.split_text(combined_text)
                for i, chunk in enumerate(chunks):
                    chunk_metadata = {
                        **base_metadata,
                        'chunk_id': i,
                        'total_chunks': len(chunks)
                    }
                    doc = Document(
                        page_content=chunk,
                        metadata=chunk_metadata
                    )
                    documents.append(doc)
        
        return documents


 
# PINECONE INGESTION
 

class PineconeIngestionPipeline:
    """
    Complete ingestion pipeline: Parse -> Chunk -> Embed -> Store
    """
    
    def __init__(self):
        """Initialize pipeline components"""
        self.parser = FABDocumentParser()
        self.chunker = FinancialDocumentChunker()
        
        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            dimensions=PINECONE_DIMENSION
        )
        
        # Initialize Pinecone
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.index = self.pc.Index(PINECONE_INDEX_NAME)
    
    def process_directory(self, directory: str = None, use_section_chunking: bool = False):
        """
        Process all PDFs in a directory
        
        Args:
            directory: Path to directory containing PDFs (defaults to 'pdfs' folder)
            use_section_chunking: Whether to use section-based chunking
        """
        # Default to 'pdfs' folder if not specified
        if directory is None:
            directory = "pdfs"
        
        print(f"\n{'='*80}")
        print(f"FAB Document Ingestion Pipeline")
        print(f"{'='*80}\n")
        
        pdf_files = list(Path(directory).glob("*.pdf"))
        
        if not pdf_files:
            print(f"No PDF files found in {directory}")
            return
        
        print(f"Found {len(pdf_files)} PDF files\n")
        
        all_documents = []
        
        # Process each PDF
        for pdf_path in pdf_files:
            pages_data = self.parser.parse_pdf(str(pdf_path))
            
            if use_section_chunking:
                documents = self.chunker.chunk_by_section(pages_data)
            else:
                documents = self.chunker.chunk_documents(pages_data)
            
            all_documents.extend(documents)
            
            print(f"  → Created {len(documents)} chunks\n")
        
        print(f"Total chunks created: {len(all_documents)}\n")
        
        # Ingest into Pinecone
        self.ingest_documents(all_documents)
    
    def ingest_documents(self, documents: List[Document], batch_size: int = 100):
        """
        Embed and store documents in Pinecone
        
        Args:
            documents: List of Document objects
            batch_size: Number of documents to process at once
        """
        print(f"Embedding and storing {len(documents)} documents...")
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            print(f"Processing batch {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}")
            
            # Extract texts and metadatas
            texts = [doc.page_content for doc in batch]
            metadatas = [doc.metadata for doc in batch]
            
            # Generate embeddings
            embeddings = self.embeddings.embed_documents(texts)
            
            # Prepare vectors for Pinecone
            vectors = []
            for j, (text, embedding, metadata) in enumerate(zip(texts, embeddings, metadatas)):
                vector_id = f"doc_{i+j}_{metadata.get('quarter', 'unknown')}_{metadata.get('page', 0)}"
                
                # Add text to metadata for retrieval
                metadata['text'] = text
                
                vectors.append({
                    'id': vector_id,
                    'values': embedding,
                    'metadata': metadata
                })
            
            # Upsert to Pinecone
            self.index.upsert(vectors=vectors)
        
        print(f"\nSuccessfully ingested {len(documents)} documents into Pinecone")
        
        # Print index stats
        stats = self.index.describe_index_stats()
        print(f"\nIndex Statistics:")
        print(f"  Total vectors: {stats.total_vector_count}")
        print(f"  Dimension: {stats.dimension}")
    
    def save_metadata(self, documents: List[Document], output_file: str = None):
        """
        Save document metadata to JSON for reference
        """
        if output_file is None:
            output_file = os.path.join(PROCESSED_DIR, f"metadata_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        metadata_summary = {
            'total_documents': len(documents),
            'ingestion_date': datetime.now().isoformat(),
            'documents': [
                {
                    'text_preview': doc.page_content[:200],
                    'metadata': doc.metadata
                }
                for doc in documents[:100]  # Save first 100 for reference
            ]
        }
        
        with open(output_file, 'w') as f:
            json.dump(metadata_summary, f, indent=2)
        
        print(f"Metadata saved to {output_file}")


 
# CLI
 

def main():
    """Main ingestion function"""
    # Run pipeline with default arguments
    pipeline = PineconeIngestionPipeline()
    pipeline.process_directory(
        directory='pdfs',
        use_section_chunking=False
    )


if __name__ == "__main__":
    main()
