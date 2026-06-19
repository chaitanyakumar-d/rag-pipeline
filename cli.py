"""
Simple CLI interface for the RAG pipeline.
"""
import argparse
import sys
from pathlib import Path
from rag_pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline CLI")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents")
    ingest_parser.add_argument("source", help="File or directory path")
    ingest_parser.add_argument(
        "--directory", 
        action="store_true", 
        help="Treat source as directory"
    )

    # Query command
    query_parser = subparsers.add_parser("query", help="Query the RAG pipeline")
    query_parser.add_argument("question", help="Question to ask")
    query_parser.add_argument(
        "--top-k", 
        type=int, 
        default=4, 
        help="Number of documents to retrieve"
    )
    query_parser.add_argument(
        "--show-sources", 
        action="store_true", 
        help="Show source documents"
    )

    # Clear command
    clear_parser = subparsers.add_parser("clear", help="Clear vector store")

    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show pipeline stats")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Initialize pipeline
    pipeline = RAGPipeline()

    # Execute command
    if args.command == "ingest":
        if not Path(args.source).exists():
            print(f"Error: {args.source} does not exist")
            sys.exit(1)
        
        print(f"Ingesting from: {args.source}")
        chunks = pipeline.ingest_documents(args.source, args.directory)
        print(f"✅ Ingested {chunks} chunks")

    elif args.command == "query":
        print(f"Question: {args.question}\n")
        result = pipeline.query(
            args.question, 
            top_k=args.top_k,
            return_source_documents=args.show_sources
        )
        print(f"Answer: {result['answer']}\n")
        
        if args.show_sources and result['source_documents']:
            print("Sources:")
            for i, doc in enumerate(result['source_documents'], 1):
                print(f"\n{i}. {doc.page_content[:200]}...")

    elif args.command == "clear":
        pipeline.clear_vector_store()
        print("✅ Vector store cleared")

    elif args.command == "stats":
        stats = pipeline.get_stats()
        print("Pipeline Configuration:")
        for key, value in stats['config'].items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
