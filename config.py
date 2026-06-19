"""
Configuration management for the RAG pipeline.
"""
import os
from typing import Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


class EmbeddingConfig(BaseModel):
    """Configuration for embedding models."""
    model_name: str = Field(default="text-embedding-ada-002")
    dimension: int = Field(default=1536)


class LLMConfig(BaseModel):
    """Configuration for LLM models."""
    model_name: str = Field(default="gpt-3.5-turbo")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1000, gt=0)
    api_key: str = Field(default="")


class VectorDBConfig(BaseModel):
    """Configuration for vector database."""
    db_type: Literal["chromadb", "faiss"] = Field(default="chromadb")
    persist_directory: str = Field(default="./data/chroma_db")
    collection_name: str = Field(default="documents")


class DocumentConfig(BaseModel):
    """Configuration for document processing."""
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)


class RetrievalConfig(BaseModel):
    """Configuration for retrieval."""
    top_k: int = Field(default=4, gt=0)
    similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class RAGConfig(BaseModel):
    """Main RAG pipeline configuration."""
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    vector_db: VectorDBConfig = Field(default_factory=VectorDBConfig)
    document: DocumentConfig = Field(default_factory=DocumentConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)

    @classmethod
    def from_env(cls) -> "RAGConfig":
        """Create configuration from environment variables."""
        return cls(
            embedding=EmbeddingConfig(
                model_name=os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
            ),
            llm=LLMConfig(
                model_name=os.getenv("LLM_MODEL", "gpt-3.5-turbo"),
                temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
                max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1000")),
                api_key=os.getenv("OPENAI_API_KEY", "")
            ),
            vector_db=VectorDBConfig(
                db_type=os.getenv("VECTOR_DB_TYPE", "chromadb"),
                persist_directory=os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
            ),
            document=DocumentConfig(
                chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
                chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200"))
            ),
            retrieval=RetrievalConfig(
                top_k=int(os.getenv("TOP_K_RESULTS", "4")),
                similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.7"))
            )
        )
