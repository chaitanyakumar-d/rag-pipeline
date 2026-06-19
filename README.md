# RAG Pipeline: Vector DB to LLM

A production-ready Retrieval-Augmented Generation (RAG) pipeline that connects vector databases to Large Language Models for intelligent document question-answering.

## 🎯 Features

- **Document Processing**: Load and chunk documents from PDF, TXT, DOCX formats
- **Vector Storage**: Support for ChromaDB and FAISS vector databases
- **Flexible Embeddings**: OpenAI embeddings or HuggingFace models
- **LLM Integration**: Powered by OpenAI's GPT models
- **Custom Prompts**: Easy prompt template customization
- **Retrieval with Scores**: Get similarity scores with retrieved documents
- **Production Ready**: Configurable via environment variables

## 📋 Architecture

```
User Query → Document Retrieval (Vector DB) → Context + Query → LLM → Answer
```

### Components

1. **Document Processor** (`document_processor.py`)
   - Loads documents from files/directories
   - Splits text into optimal chunks
   - Supports PDF, TXT, DOCX formats

2. **Vector Store** (`vector_store.py`)
   - ChromaDB integration for persistent storage
   - FAISS integration for fast similarity search
   - Embedding generation and management

3. **RAG Pipeline** (`rag_pipeline.py`)
   - Orchestrates the complete RAG workflow
   - Handles query processing and answer generation
   - Manages retrieval and LLM interaction

4. **Configuration** (`config.py`)
   - Environment-based configuration
   - Pydantic models for validation
   - Easy customization

## 🚀 Quick Start

### Installation

```bash
# Clone or navigate to the project directory
cd rag_pipeline

# Install dependencies
pip install -r requirements.txt
```

### Configuration

1. Copy the example environment file:
```bash
cp .env.example .env
```

2. Edit `.env` and add your OpenAI API key:
```bash
OPENAI_API_KEY=your_api_key_here
```

### Basic Usage

```python
from rag_pipeline import RAGPipeline

# Initialize pipeline
pipeline = RAGPipeline()

# Ingest documents
pipeline.ingest_text("""
    Your document content here...
""")

# Or ingest from file
pipeline.ingest_documents("path/to/document.pdf")

# Query the pipeline
result = pipeline.query("What is this document about?")
print(result['answer'])
```

## 📚 Usage Examples

### 1. Basic Text Ingestion and Querying

```python
from rag_pipeline import RAGPipeline

pipeline = RAGPipeline()

# Ingest text
text = "Python is a high-level programming language."
pipeline.ingest_text(text)

# Query
result = pipeline.query("What is Python?")
print(result['answer'])
```

### 2. Document File Ingestion

```python
# Ingest a single document
pipeline.ingest_documents("document.pdf", is_directory=False)

# Ingest all documents in a directory
pipeline.ingest_documents("./documents", is_directory=True)
```

### 3. Custom Prompt Template

```python
custom_prompt = """You are a technical expert. Answer based on this context.

Context:
{context}

Question: {question}

Answer:"""

result = pipeline.query_with_custom_prompt(
    question="Explain the concept",
    prompt_template=custom_prompt
)
```

### 4. Retrieval with Similarity Scores

```python
results = pipeline.retrieve_with_scores("query text", top_k=5)

for doc, score in results:
    print(f"Score: {score}, Content: {doc.page_content}")
```

### 5. Getting Source Documents

```python
result = pipeline.query(
    "What is AI?",
    return_source_documents=True
)

print(f"Answer: {result['answer']}")
print(f"Sources: {len(result['source_documents'])}")

for doc in result['source_documents']:
    print(f"- {doc.page_content[:100]}...")
```

## 🔧 Configuration Options

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | Required |
| `VECTOR_DB_TYPE` | Vector DB type (chromadb/faiss) | chromadb |
| `CHROMA_PERSIST_DIR` | ChromaDB storage directory | ./data/chroma_db |
| `EMBEDDING_MODEL` | Embedding model name | text-embedding-ada-002 |
| `LLM_MODEL` | LLM model name | gpt-3.5-turbo |
| `LLM_TEMPERATURE` | LLM temperature | 0.7 |
| `LLM_MAX_TOKENS` | Max tokens for LLM response | 1000 |
| `CHUNK_SIZE` | Document chunk size | 1000 |
| `CHUNK_OVERLAP` | Overlap between chunks | 200 |
| `TOP_K_RESULTS` | Number of documents to retrieve | 4 |

### Programmatic Configuration

```python
from config import RAGConfig, LLMConfig, VectorDBConfig

config = RAGConfig(
    llm=LLMConfig(
        model_name="gpt-4",
        temperature=0.5,
        max_tokens=2000
    ),
    vector_db=VectorDBConfig(
        db_type="faiss",
        persist_directory="./my_vector_db"
    )
)

pipeline = RAGPipeline(config=config)
```

## 🧪 Running Examples

```bash
# Run all examples
python examples.py
```

The examples demonstrate:
- Basic RAG pipeline usage
- Document file ingestion
- Custom prompt templates
- Retrieval with similarity scores
- Pipeline statistics

## 📁 Project Structure

```
rag_pipeline/
├── config.py              # Configuration management
├── document_processor.py  # Document loading and chunking
├── vector_store.py        # Vector database implementations
├── rag_pipeline.py        # Main RAG pipeline orchestrator
├── examples.py            # Usage examples
├── requirements.txt       # Python dependencies
├── .env.example          # Example environment variables
└── README.md             # This file
```

## 🔍 How It Works

1. **Document Ingestion**
   - Documents are loaded and split into chunks
   - Chunks are converted to embeddings
   - Embeddings stored in vector database

2. **Query Processing**
   - User query is converted to embedding
   - Similar documents retrieved from vector DB
   - Retrieved documents provide context

3. **Answer Generation**
   - Context + query sent to LLM
   - LLM generates answer based on context
   - Answer returned with optional sources

## 🛠️ Advanced Features

### Vector Database Selection

#### ChromaDB (Recommended for Persistence)
```python
config = RAGConfig(
    vector_db=VectorDBConfig(
        db_type="chromadb",
        persist_directory="./data/chroma_db"
    )
)
```

#### FAISS (Recommended for Speed)
```python
config = RAGConfig(
    vector_db=VectorDBConfig(
        db_type="faiss",
        persist_directory="./data/faiss_index"
    )
)
```

### Custom Embeddings

Use HuggingFace embeddings instead of OpenAI:
```python
# Set in .env
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Or programmatically
vector_store = create_vector_store(
    db_type="chromadb",
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    use_openai=False
)
```

### Clear Vector Store

```python
pipeline.clear_vector_store()
```

## 🚨 Error Handling

The pipeline includes comprehensive error handling:
- Validates file formats before loading
- Checks for API key presence
- Handles missing documents gracefully
- Provides clear error messages

## 📊 Performance Tips

1. **Chunk Size**: Adjust based on document type
   - Technical docs: 500-1000 tokens
   - General text: 1000-1500 tokens

2. **Top K Results**: Balance between context and noise
   - Start with 3-5 documents
   - Increase if answers lack detail

3. **Vector DB Choice**:
   - ChromaDB: Better for persistent storage
   - FAISS: Faster for large-scale retrieval

## 🤝 Contributing

Feel free to extend this pipeline with:
- Additional document loaders
- More vector database backends
- Custom retrieval strategies
- Advanced prompt templates

## 📝 License

MIT License - feel free to use in your projects!

## 🙏 Acknowledgments

Built with:
- [LangChain](https://langchain.com/) - RAG framework
- [ChromaDB](https://www.trychroma.com/) - Vector database
- [OpenAI](https://openai.com/) - LLM and embeddings
- [FAISS](https://github.com/facebookresearch/faiss) - Similarity search

## 📞 Support

For issues or questions, please open an issue on the repository.

Happy RAG building! 🚀
