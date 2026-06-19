"""
Vector store module for managing document embeddings and retrieval.
"""
import os
from typing import List, Optional, Tuple
from abc import ABC, abstractmethod

from langchain.schema import Document
from langchain.vectorstores import Chroma, FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.embeddings import HuggingFaceEmbeddings


class VectorStoreBase(ABC):
    """Abstract base class for vector stores."""

    @abstractmethod
    def add_documents(self, documents: List[Document]) -> List[str]:
        """Add documents to the vector store."""
        pass

    @abstractmethod
    def similarity_search(
        self, 
        query: str, 
        k: int = 4,
        score_threshold: Optional[float] = None
    ) -> List[Document]:
        """Search for similar documents."""
        pass

    @abstractmethod
    def similarity_search_with_score(
        self, 
        query: str, 
        k: int = 4
    ) -> List[Tuple[Document, float]]:
        """Search for similar documents with relevance scores."""
        pass

    @abstractmethod
    def delete_collection(self):
        """Delete the vector store collection."""
        pass


class ChromaVectorStore(VectorStoreBase):
    """ChromaDB vector store implementation."""

    def __init__(
        self,
        collection_name: str,
        persist_directory: str,
        embedding_model: str = "text-embedding-ada-002",
        use_openai: bool = True
    ):
        """
        Initialize ChromaDB vector store.

        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist the database
            embedding_model: Name of the embedding model
            use_openai: Whether to use OpenAI embeddings
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        # Initialize embeddings
        if use_openai:
            self.embeddings = OpenAIEmbeddings(model=embedding_model)
        else:
            self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

        # Create or load vector store
        os.makedirs(persist_directory, exist_ok=True)
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_directory
        )

    def add_documents(self, documents: List[Document]) -> List[str]:
        """Add documents to ChromaDB."""
        ids = self.vector_store.add_documents(documents)
        self.vector_store.persist()
        return ids

    def similarity_search(
        self, 
        query: str, 
        k: int = 4,
        score_threshold: Optional[float] = None
    ) -> List[Document]:
        """Search for similar documents in ChromaDB."""
        if score_threshold is not None:
            results = self.vector_store.similarity_search_with_score(query, k=k)
            return [doc for doc, score in results if score >= score_threshold]
        return self.vector_store.similarity_search(query, k=k)

    def similarity_search_with_score(
        self, 
        query: str, 
        k: int = 4
    ) -> List[Tuple[Document, float]]:
        """Search for similar documents with scores."""
        return self.vector_store.similarity_search_with_score(query, k=k)

    def delete_collection(self):
        """Delete the ChromaDB collection."""
        self.vector_store.delete_collection()

    def get_retriever(self, k: int = 4):
        """Get a retriever for the vector store."""
        return self.vector_store.as_retriever(search_kwargs={"k": k})


class FAISSVectorStore(VectorStoreBase):
    """FAISS vector store implementation."""

    def __init__(
        self,
        persist_directory: str,
        embedding_model: str = "text-embedding-ada-002",
        use_openai: bool = True
    ):
        """
        Initialize FAISS vector store.

        Args:
            persist_directory: Directory to persist the index
            embedding_model: Name of the embedding model
            use_openai: Whether to use OpenAI embeddings
        """
        self.persist_directory = persist_directory
        self.index_path = os.path.join(persist_directory, "faiss_index")

        # Initialize embeddings
        if use_openai:
            self.embeddings = OpenAIEmbeddings(model=embedding_model)
        else:
            self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

        # Create or load vector store
        os.makedirs(persist_directory, exist_ok=True)
        
        if os.path.exists(self.index_path):
            self.vector_store = FAISS.load_local(
                self.index_path, 
                self.embeddings,
                allow_dangerous_deserialization=True
            )
        else:
            self.vector_store = None

    def add_documents(self, documents: List[Document]) -> List[str]:
        """Add documents to FAISS."""
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
        else:
            self.vector_store.add_documents(documents)
        
        # Persist the index
        self.vector_store.save_local(self.index_path)
        return [str(i) for i in range(len(documents))]

    def similarity_search(
        self, 
        query: str, 
        k: int = 4,
        score_threshold: Optional[float] = None
    ) -> List[Document]:
        """Search for similar documents in FAISS."""
        if self.vector_store is None:
            return []
        
        if score_threshold is not None:
            results = self.vector_store.similarity_search_with_score(query, k=k)
            return [doc for doc, score in results if score <= score_threshold]
        return self.vector_store.similarity_search(query, k=k)

    def similarity_search_with_score(
        self, 
        query: str, 
        k: int = 4
    ) -> List[Tuple[Document, float]]:
        """Search for similar documents with scores."""
        if self.vector_store is None:
            return []
        return self.vector_store.similarity_search_with_score(query, k=k)

    def delete_collection(self):
        """Delete the FAISS index."""
        if os.path.exists(self.index_path):
            os.remove(self.index_path)
        self.vector_store = None

    def get_retriever(self, k: int = 4):
        """Get a retriever for the vector store."""
        if self.vector_store is None:
            raise ValueError("Vector store is not initialized. Add documents first.")
        return self.vector_store.as_retriever(search_kwargs={"k": k})


def create_vector_store(
    db_type: str,
    collection_name: str = "documents",
    persist_directory: str = "./data/vector_db",
    embedding_model: str = "text-embedding-ada-002",
    use_openai: bool = True
) -> VectorStoreBase:
    """
    Factory function to create a vector store.

    Args:
        db_type: Type of vector database ("chromadb" or "faiss")
        collection_name: Name of the collection
        persist_directory: Directory to persist the database
        embedding_model: Name of the embedding model
        use_openai: Whether to use OpenAI embeddings

    Returns:
        VectorStoreBase implementation

    Raises:
        ValueError: If db_type is not supported
    """
    if db_type.lower() == "chromadb":
        return ChromaVectorStore(
            collection_name=collection_name,
            persist_directory=persist_directory,
            embedding_model=embedding_model,
            use_openai=use_openai
        )
    elif db_type.lower() == "faiss":
        return FAISSVectorStore(
            persist_directory=persist_directory,
            embedding_model=embedding_model,
            use_openai=use_openai
        )
    else:
        raise ValueError(f"Unsupported vector database type: {db_type}")
