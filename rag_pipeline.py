"""
Main RAG Pipeline implementation that orchestrates document retrieval and LLM generation.
"""
from typing import List, Dict, Optional, Any
from langchain.schema import Document
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

from config import RAGConfig
from document_processor import DocumentProcessor
from vector_store import create_vector_store, VectorStoreBase


class RAGPipeline:
    """
    Complete RAG pipeline that orchestrates document processing, 
    vector storage, retrieval, and LLM generation.
    """

    def __init__(self, config: Optional[RAGConfig] = None):
        """
        Initialize the RAG pipeline.

        Args:
            config: Configuration object. If None, loads from environment.
        """
        self.config = config or RAGConfig.from_env()
        
        # Initialize components
        self.document_processor = DocumentProcessor(
            chunk_size=self.config.document.chunk_size,
            chunk_overlap=self.config.document.chunk_overlap
        )
        
        self.vector_store = create_vector_store(
            db_type=self.config.vector_db.db_type,
            collection_name=self.config.vector_db.collection_name,
            persist_directory=self.config.vector_db.persist_directory,
            embedding_model=self.config.embedding.model_name,
            use_openai=True
        )
        
        self.llm = ChatOpenAI(
            model=self.config.llm.model_name,
            temperature=self.config.llm.temperature,
            max_tokens=self.config.llm.max_tokens,
            api_key=self.config.llm.api_key
        )
        
        # Default prompt template
        self.prompt_template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Use three sentences maximum and keep the answer as concise as possible.

Context:
{context}

Question: {question}

Helpful Answer:"""

        self.prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["context", "question"]
        )

    def ingest_documents(
        self, 
        source: str, 
        is_directory: bool = False
    ) -> int:
        """
        Ingest documents from a file or directory into the vector store.

        Args:
            source: File path or directory path
            is_directory: Whether the source is a directory

        Returns:
            Number of document chunks added
        """
        # Process documents
        documents = self.document_processor.process_documents(
            source=source,
            is_directory=is_directory
        )
        
        # Add to vector store
        self.vector_store.add_documents(documents)
        
        return len(documents)

    def ingest_text(self, text: str, metadata: Optional[Dict] = None) -> int:
        """
        Ingest raw text into the vector store.

        Args:
            text: Raw text to ingest
            metadata: Optional metadata

        Returns:
            Number of document chunks added
        """
        documents = self.document_processor.process_text(text, metadata)
        self.vector_store.add_documents(documents)
        return len(documents)

    def retrieve_documents(
        self, 
        query: str, 
        top_k: Optional[int] = None
    ) -> List[Document]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Query string
            top_k: Number of documents to retrieve

        Returns:
            List of relevant documents
        """
        k = top_k or self.config.retrieval.top_k
        return self.vector_store.similarity_search(query, k=k)

    def retrieve_with_scores(
        self, 
        query: str, 
        top_k: Optional[int] = None
    ) -> List[tuple]:
        """
        Retrieve relevant documents with similarity scores.

        Args:
            query: Query string
            top_k: Number of documents to retrieve

        Returns:
            List of (document, score) tuples
        """
        k = top_k or self.config.retrieval.top_k
        return self.vector_store.similarity_search_with_score(query, k=k)

    def query(
        self, 
        question: str, 
        top_k: Optional[int] = None,
        return_source_documents: bool = False
    ) -> Dict[str, Any]:
        """
        Query the RAG pipeline with a question.

        Args:
            question: Question to answer
            top_k: Number of documents to retrieve
            return_source_documents: Whether to return source documents

        Returns:
            Dictionary containing answer and optionally source documents
        """
        # Retrieve relevant documents
        k = top_k or self.config.retrieval.top_k
        retriever = self.vector_store.get_retriever(k=k)
        
        # Create QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=return_source_documents,
            chain_type_kwargs={"prompt": self.prompt}
        )
        
        # Get answer
        result = qa_chain.invoke({"query": question})
        
        return {
            "question": question,
            "answer": result["result"],
            "source_documents": result.get("source_documents", []) if return_source_documents else []
        }

    def query_with_custom_prompt(
        self, 
        question: str, 
        prompt_template: str,
        top_k: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Query with a custom prompt template.

        Args:
            question: Question to answer
            prompt_template: Custom prompt template
            top_k: Number of documents to retrieve

        Returns:
            Dictionary containing answer and source documents
        """
        custom_prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        k = top_k or self.config.retrieval.top_k
        retriever = self.vector_store.get_retriever(k=k)
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": custom_prompt}
        )
        
        result = qa_chain.invoke({"query": question})
        
        return {
            "question": question,
            "answer": result["result"],
            "source_documents": result.get("source_documents", [])
        }

    def chat(
        self, 
        question: str, 
        chat_history: Optional[List[tuple]] = None
    ) -> str:
        """
        Simple chat interface without retrieval.

        Args:
            question: User question
            chat_history: Optional chat history

        Returns:
            LLM response
        """
        response = self.llm.invoke(question)
        return response.content

    def clear_vector_store(self):
        """Clear all documents from the vector store."""
        self.vector_store.delete_collection()

    def update_prompt_template(self, template: str):
        """
        Update the prompt template.

        Args:
            template: New prompt template string
        """
        self.prompt_template = template
        self.prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )

    def get_stats(self) -> Dict[str, Any]:
        """
        Get pipeline statistics.

        Returns:
            Dictionary with pipeline statistics
        """
        return {
            "config": {
                "vector_db_type": self.config.vector_db.db_type,
                "embedding_model": self.config.embedding.model_name,
                "llm_model": self.config.llm.model_name,
                "chunk_size": self.config.document.chunk_size,
                "top_k": self.config.retrieval.top_k
            }
        }
