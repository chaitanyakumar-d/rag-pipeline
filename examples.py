"""
Example usage of the RAG Pipeline.
"""
import os
from rag_pipeline import RAGPipeline
from config import RAGConfig


def example_basic_usage():
    """Basic usage example with text ingestion and querying."""
    print("=" * 80)
    print("Example 1: Basic RAG Pipeline Usage")
    print("=" * 80)
    
    # Initialize pipeline
    pipeline = RAGPipeline()
    
    # Sample documents to ingest
    documents = [
        """
        Artificial Intelligence (AI) is the simulation of human intelligence processes 
        by machines, especially computer systems. These processes include learning, 
        reasoning, and self-correction. AI applications include expert systems, 
        natural language processing, speech recognition and machine vision.
        """,
        """
        Machine Learning is a subset of AI that enables systems to learn and improve 
        from experience without being explicitly programmed. It focuses on the 
        development of computer programs that can access data and use it to learn 
        for themselves.
        """,
        """
        Deep Learning is a subset of machine learning that uses neural networks with 
        multiple layers. These neural networks attempt to simulate the behavior of 
        the human brain to learn from large amounts of data.
        """,
        """
        Natural Language Processing (NLP) is a branch of AI that helps computers 
        understand, interpret and manipulate human language. NLP draws from many 
        disciplines, including computer science and computational linguistics.
        """
    ]
    
    # Ingest documents
    print("\n📚 Ingesting documents...")
    total_chunks = 0
    for i, doc in enumerate(documents, 1):
        chunks = pipeline.ingest_text(doc, metadata={"source": f"doc_{i}"})
        total_chunks += chunks
        print(f"  Document {i}: {chunks} chunks")
    
    print(f"\n✅ Total chunks ingested: {total_chunks}")
    
    # Query the pipeline
    print("\n" + "=" * 80)
    print("🔍 Querying the RAG Pipeline")
    print("=" * 80)
    
    questions = [
        "What is Artificial Intelligence?",
        "How does machine learning work?",
        "What is the relationship between AI, ML, and Deep Learning?"
    ]
    
    for question in questions:
        print(f"\n❓ Question: {question}")
        result = pipeline.query(question, return_source_documents=True)
        print(f"💡 Answer: {result['answer']}")
        print(f"📄 Sources used: {len(result['source_documents'])}")


def example_document_ingestion():
    """Example with document file ingestion."""
    print("\n" + "=" * 80)
    print("Example 2: Document File Ingestion")
    print("=" * 80)
    
    pipeline = RAGPipeline()
    
    # Create a sample document
    sample_doc_path = "./data/sample_document.txt"
    os.makedirs("./data", exist_ok=True)
    
    with open(sample_doc_path, "w") as f:
        f.write("""
        The Python programming language is a high-level, interpreted language known 
        for its simplicity and readability. It was created by Guido van Rossum and 
        first released in 1991.
        
        Python supports multiple programming paradigms, including procedural, 
        object-oriented, and functional programming. It has a comprehensive standard 
        library and a large ecosystem of third-party packages.
        
        Python is widely used in web development, data science, machine learning, 
        artificial intelligence, scientific computing, and automation. Popular 
        frameworks include Django and Flask for web development, and NumPy, Pandas, 
        and Scikit-learn for data science.
        """)
    
    print(f"\n📄 Created sample document: {sample_doc_path}")
    
    # Ingest the document
    print("\n📚 Ingesting document...")
    chunks = pipeline.ingest_documents(sample_doc_path, is_directory=False)
    print(f"✅ Ingested {chunks} chunks")
    
    # Query
    question = "What is Python used for?"
    print(f"\n❓ Question: {question}")
    result = pipeline.query(question, return_source_documents=True)
    print(f"💡 Answer: {result['answer']}")
    
    # Show source documents
    if result['source_documents']:
        print("\n📚 Source Documents:")
        for i, doc in enumerate(result['source_documents'], 1):
            print(f"\n  Source {i}:")
            print(f"  {doc.page_content[:200]}...")


def example_custom_prompt():
    """Example with custom prompt template."""
    print("\n" + "=" * 80)
    print("Example 3: Custom Prompt Template")
    print("=" * 80)
    
    pipeline = RAGPipeline()
    
    # Ingest some data
    text = """
    The Transformer architecture, introduced in the paper 'Attention is All You Need', 
    revolutionized natural language processing. It uses self-attention mechanisms 
    instead of recurrent layers, allowing for better parallelization and capturing 
    long-range dependencies in text.
    """
    
    pipeline.ingest_text(text)
    
    # Custom prompt for detailed explanations
    custom_prompt = """You are a technical expert. Use the following context to provide 
a detailed, technical explanation to the question. Include relevant technical terms 
and concepts.

Context:
{context}

Question: {question}

Detailed Technical Answer:"""
    
    question = "What is the Transformer architecture?"
    print(f"\n❓ Question: {question}")
    
    # Query with custom prompt
    result = pipeline.query_with_custom_prompt(
        question=question,
        prompt_template=custom_prompt
    )
    
    print(f"💡 Answer: {result['answer']}")


def example_retrieval_with_scores():
    """Example showing document retrieval with similarity scores."""
    print("\n" + "=" * 80)
    print("Example 4: Retrieval with Similarity Scores")
    print("=" * 80)
    
    pipeline = RAGPipeline()
    
    # Ingest multiple documents
    documents = [
        "Python is a programming language.",
        "JavaScript is used for web development.",
        "Python is popular in data science.",
        "Java is an object-oriented language."
    ]
    
    for doc in documents:
        pipeline.ingest_text(doc)
    
    query = "Python programming"
    print(f"\n🔍 Query: {query}")
    
    # Retrieve with scores
    results = pipeline.retrieve_with_scores(query, top_k=3)
    
    print("\n📊 Retrieved Documents with Scores:")
    for i, (doc, score) in enumerate(results, 1):
        print(f"\n  {i}. Score: {score:.4f}")
        print(f"     Content: {doc.page_content}")


def example_pipeline_stats():
    """Example showing pipeline statistics."""
    print("\n" + "=" * 80)
    print("Example 5: Pipeline Statistics")
    print("=" * 80)
    
    pipeline = RAGPipeline()
    
    stats = pipeline.get_stats()
    
    print("\n📊 Pipeline Configuration:")
    for key, value in stats['config'].items():
        print(f"  {key}: {value}")


def main():
    """Run all examples."""
    print("\n" + "=" * 80)
    print("🚀 RAG Pipeline Examples")
    print("=" * 80)
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n⚠️  Warning: OPENAI_API_KEY not found in environment variables.")
        print("Please set your OpenAI API key to run these examples.")
        print("\nYou can set it by:")
        print("  1. Creating a .env file with: OPENAI_API_KEY=your_key_here")
        print("  2. Or export it: export OPENAI_API_KEY=your_key_here")
        return
    
    try:
        # Run examples
        example_basic_usage()
        example_document_ingestion()
        example_custom_prompt()
        example_retrieval_with_scores()
        example_pipeline_stats()
        
        print("\n" + "=" * 80)
        print("✅ All examples completed successfully!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure you have:")
        print("  1. Installed all dependencies: pip install -r requirements.txt")
        print("  2. Set your OPENAI_API_KEY")


if __name__ == "__main__":
    main()
