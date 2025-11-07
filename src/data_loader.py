"""
Enhanced Data Loader with PyMuPDF and LangChain Document Structure
Supports: PDF, TXT, CSV, DOCX, XLSX, JSON
"""
from pathlib import Path
from typing import List, Union, BinaryIO
import io
import tempfile
from loguru import logger

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    CSVLoader,
    Docx2txtLoader,
    UnstructuredExcelLoader,
    JSONLoader
)

class EnhancedDocumentLoader:
    """
    Enterprise-grade document loader with support for multiple file formats.
    Uses PyMuPDF for superior PDF parsing and maintains LangChain document structure.
    """
    
    def __init__(self):
        self.supported_formats = {
            '.pdf': self._load_pdf,
            '.txt': self._load_text,
            '.csv': self._load_csv,
            '.docx': self._load_docx,
            '.xlsx': self._load_excel,
            '.json': self._load_json
        }
        logger.info("Enhanced Document Loader initialized")
    
    def load_from_file(self, file_path: Union[str, Path]) -> List[Document]:
        """
        Load documents from a file path.
        
        Args:
            file_path: Path to the file
            
        Returns:
            List of LangChain Document objects
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_ext = file_path.suffix.lower()
        
        if file_ext not in self.supported_formats:
            logger.error(f"Unsupported file format: {file_ext}")
            raise ValueError(f"Unsupported file format: {file_ext}")
        
        try:
            logger.info(f"Loading file: {file_path} (format: {file_ext})")
            documents = self.supported_formats[file_ext](str(file_path))
            logger.success(f"Loaded {len(documents)} document(s) from {file_path.name}")
            return documents
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            raise
    
    def load_from_bytes(self, file_bytes: bytes, filename: str) -> List[Document]:
        """
        Load documents from bytes (for file uploads).
        
        Args:
            file_bytes: File content as bytes
            filename: Original filename with extension
            
        Returns:
            List of LangChain Document objects
        """
        file_ext = Path(filename).suffix.lower()
        
        if file_ext not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {file_ext}")
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            tmp_file.write(file_bytes)
            tmp_path = tmp_file.name
        
        try:
            documents = self.load_from_file(tmp_path)
            
            # Update metadata with original filename
            for doc in documents:
                doc.metadata['source'] = filename
                doc.metadata['original_filename'] = filename
            
            return documents
        finally:
            # Cleanup temp file
            Path(tmp_path).unlink(missing_ok=True)
    
    def _load_pdf(self, file_path: str) -> List[Document]:
        """Load PDF using PyMuPDF for better parsing"""
        try:
            loader = PyMuPDFLoader(file_path)
            documents = loader.load()
            
            # Enhance metadata
            for idx, doc in enumerate(documents):
                doc.metadata.update({
                    'page_number': idx + 1,
                    'file_type': 'pdf',
                    'loader': 'PyMuPDF'
                })
            
            logger.debug(f"Loaded {len(documents)} pages from PDF")
            return documents
        except Exception as e:
            logger.error(f"PyMuPDF loading failed: {e}")
            raise
    
    def _load_text(self, file_path: str) -> List[Document]:
        """Load plain text file"""
        try:
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()
            
            for doc in documents:
                doc.metadata.update({
                    'file_type': 'txt',
                    'loader': 'TextLoader'
                })
            
            return documents
        except Exception as e:
            logger.error(f"Text loading failed: {e}")
            raise
    
    def _load_csv(self, file_path: str) -> List[Document]:
        """Load CSV file"""
        try:
            loader = CSVLoader(file_path, encoding='utf-8')
            documents = loader.load()
            
            for doc in documents:
                doc.metadata.update({
                    'file_type': 'csv',
                    'loader': 'CSVLoader'
                })
            
            return documents
        except Exception as e:
            logger.error(f"CSV loading failed: {e}")
            raise
    
    def _load_docx(self, file_path: str) -> List[Document]:
        """Load Word document"""
        try:
            loader = Docx2txtLoader(file_path)
            documents = loader.load()
            
            for doc in documents:
                doc.metadata.update({
                    'file_type': 'docx',
                    'loader': 'Docx2txtLoader'
                })
            
            return documents
        except Exception as e:
            logger.error(f"DOCX loading failed: {e}")
            raise
    
    def _load_excel(self, file_path: str) -> List[Document]:
        """Load Excel file"""
        try:
            loader = UnstructuredExcelLoader(file_path)
            documents = loader.load()
            
            for doc in documents:
                doc.metadata.update({
                    'file_type': 'xlsx',
                    'loader': 'UnstructuredExcelLoader'
                })
            
            return documents
        except Exception as e:
            logger.error(f"Excel loading failed: {e}")
            raise
    
    def _load_json(self, file_path: str) -> List[Document]:
        """Load JSON file"""
        try:
            loader = JSONLoader(
                file_path=file_path,
                jq_schema='.',
                text_content=False
            )
            documents = loader.load()
            
            for doc in documents:
                doc.metadata.update({
                    'file_type': 'json',
                    'loader': 'JSONLoader'
                })
            
            return documents
        except Exception as e:
            logger.error(f"JSON loading failed: {e}")
            raise
    
    def load_directory(self, directory_path: Union[str, Path]) -> List[Document]:
        """
        Load all supported documents from a directory recursively.
        
        Args:
            directory_path: Path to directory
            
        Returns:
            List of all loaded documents
        """
        directory_path = Path(directory_path)
        all_documents = []
        
        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        for file_path in directory_path.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_formats:
                try:
                    documents = self.load_from_file(file_path)
                    all_documents.extend(documents)
                except Exception as e:
                    logger.warning(f"Skipping {file_path}: {e}")
                    continue
        
        logger.info(f"Loaded {len(all_documents)} documents from {directory_path}")
        return all_documents


# Backward compatibility function
def load_all_documents(data_dir: str) -> List[Document]:
    """
    Legacy function for backward compatibility.
    Load all supported files from the data directory.
    """
    loader = EnhancedDocumentLoader()
    return loader.load_directory(data_dir)