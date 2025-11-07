"""
Enhanced Embedding Pipeline with Optimized Chunking
"""
from typing import List
import numpy as np
from loguru import logger

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from config import settings


class EnhancedEmbeddingPipeline:
    """
    Production-grade embedding pipeline with optimized chunking strategies.
    Maintains LangChain document structure throughout the pipeline.
    """
    
    def __init__(
        self,
        model_name: str = None,
        chunk_size: int = None,
        chunk_overlap: int = None
    ):
        """
        Initialize embedding pipeline.
        
        Args:
            model_name: Name of the embedding model
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        
        # Load embedding model
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        logger.success(f"Embedding model loaded: {self.model_name}")
        
        # Initialize text splitter with optimized separators
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=[
                "\n\n\n",  # Multiple line breaks
                "\n\n",    # Paragraph breaks
                "\n",      # Line breaks
                ". ",      # Sentence endings
                "! ",
                "? ",
                "; ",
                ", ",
                " ",       # Words
                ""         # Characters
            ],
            keep_separator=True
        )
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into optimized chunks while preserving metadata.
        
        Args:
            documents: List of LangChain Document objects
            
        Returns:
            List of chunked Document objects with enhanced metadata
        """
        if not documents:
            logger.warning("No documents provided for chunking")
            return []
        
        logger.info(f"Chunking {len(documents)} documents...")
        
        try:
            chunks = self.text_splitter.split_documents(documents)
            
            # Enhance chunk metadata
            for idx, chunk in enumerate(chunks):
                chunk.metadata.update({
                    'chunk_id': idx,
                    'chunk_size': len(chunk.page_content),
                    'chunking_strategy': 'RecursiveCharacterTextSplitter'
                })
            
            logger.success(f"Created {len(chunks)} chunks from {len(documents)} documents")
            return chunks
            
        except Exception as e:
            logger.error(f"Chunking failed: {e}")
            raise
    
    def embed_chunks(self, chunks: List[Document]) -> np.ndarray:
        """
        Generate embeddings for document chunks.
        
        Args:
            chunks: List of chunked Document objects
            
        Returns:
            NumPy array of embeddings
        """
        if not chunks:
            logger.warning("No chunks provided for embedding")
            return np.array([])
        
        texts = [chunk.page_content for chunk in chunks]
        
        logger.info(f"Generating embeddings for {len(texts)} chunks...")
        
        try:
            embeddings = self.model.encode(
                texts,
                show_progress_bar=True,
                batch_size=32,  # Optimize for performance
                normalize_embeddings=True  # L2 normalization for better similarity
            )
            
            logger.success(f"Generated embeddings: shape={embeddings.shape}")
            return embeddings
            
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise
    
    def process_documents(self, documents: List[Document]) -> tuple[List[Document], np.ndarray]:
        """
        Complete pipeline: chunk documents and generate embeddings.
        
        Args:
            documents: List of raw Document objects
            
        Returns:
            Tuple of (chunked documents, embeddings)
        """
        chunks = self.chunk_documents(documents)
        embeddings = self.embed_chunks(chunks)
        return chunks, embeddings
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embedding model"""
        return self.model.get_sentence_embedding_dimension()


# Example usage
if __name__ == "__main__":
    from src.data_loader import load_all_documents
    
    docs = load_all_documents("data")
    pipeline = EnhancedEmbeddingPipeline()
    
    chunks, embeddings = pipeline.process_documents(docs)
    
    print(f"Processed {len(docs)} documents into {len(chunks)} chunks")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"Sample chunk metadata: {chunks[0].metadata if chunks else 'N/A'}")