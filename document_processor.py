"""
Document processing module for loading and chunking documents.
"""
import os
from typing import List, Optional
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    DirectoryLoader
)


class DocumentProcessor:
    """Handles document loading and chunking for the RAG pipeline."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the document processor.

        Args:
            chunk_size: Size of each text chunk
            chunk_overlap: Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def load_document(self, file_path: str) -> List[Document]:
        """
        Load a single document from a file path.

        Args:
            file_path: Path to the document file

        Returns:
            List of Document objects

        Raises:
            ValueError: If file type is not supported
        """
        file_extension = Path(file_path).suffix.lower()

        loaders = {
            '.pdf': PyPDFLoader,
            '.txt': TextLoader,
            '.docx': Docx2txtLoader,
            '.doc': Docx2txtLoader
        }

        loader_class = loaders.get(file_extension)
        if not loader_class:
            raise ValueError(
                f"Unsupported file type: {file_extension}. "
                f"Supported types: {', '.join(loaders.keys())}"
            )

        loader = loader_class(file_path)
        return loader.load()

    def load_directory(
        self, 
        directory_path: str, 
        glob_pattern: str = "**/*.*",
        recursive: bool = True
    ) -> List[Document]:
        """
        Load all documents from a directory.

        Args:
            directory_path: Path to the directory
            glob_pattern: Pattern to match files
            recursive: Whether to search recursively

        Returns:
            List of Document objects
        """
        documents = []
        
        # Load PDFs
        try:
            pdf_loader = DirectoryLoader(
                directory_path,
                glob="**/*.pdf" if recursive else "*.pdf",
                loader_cls=PyPDFLoader
            )
            documents.extend(pdf_loader.load())
        except Exception as e:
            print(f"Warning: Error loading PDFs: {e}")

        # Load text files
        try:
            txt_loader = DirectoryLoader(
                directory_path,
                glob="**/*.txt" if recursive else "*.txt",
                loader_cls=TextLoader
            )
            documents.extend(txt_loader.load())
        except Exception as e:
            print(f"Warning: Error loading text files: {e}")

        return documents

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks.

        Args:
            documents: List of Document objects to split

        Returns:
            List of chunked Document objects
        """
        return self.text_splitter.split_documents(documents)

    def process_documents(
        self, 
        source: str,
        is_directory: bool = False
    ) -> List[Document]:
        """
        Load and process documents from a file or directory.

        Args:
            source: File path or directory path
            is_directory: Whether the source is a directory

        Returns:
            List of processed and chunked Document objects
        """
        if is_directory:
            documents = self.load_directory(source)
        else:
            documents = self.load_document(source)

        chunked_documents = self.split_documents(documents)
        
        print(f"Loaded {len(documents)} document(s)")
        print(f"Split into {len(chunked_documents)} chunks")
        
        return chunked_documents

    def process_text(self, text: str, metadata: Optional[dict] = None) -> List[Document]:
        """
        Process raw text into chunks.

        Args:
            text: Raw text string
            metadata: Optional metadata to attach to documents

        Returns:
            List of chunked Document objects
        """
        document = Document(page_content=text, metadata=metadata or {})
        return self.text_splitter.split_documents([document])
