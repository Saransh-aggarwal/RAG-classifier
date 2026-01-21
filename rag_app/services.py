import os
import json
import logging
from typing import Dict, Any, List, Optional
from pypdf import PdfReader
from openai import OpenAI
from django.conf import settings

# Haystack Imports
from haystack import Pipeline, Document, component
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.components.embedders import SentenceTransformersDocumentEmbedder, SentenceTransformersTextEmbedder
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.components.retrievers import FilterRetriever
from haystack.components.joiners import DocumentJoiner
from haystack.components.rankers import SentenceTransformersSimilarityRanker
from haystack.components.generators import OpenAIGenerator
from haystack.components.builders import PromptBuilder
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack_integrations.document_stores.chroma import ChromaDocumentStore
from haystack_integrations.components.retrievers.chroma import ChromaEmbeddingRetriever

logger = logging.getLogger(__name__)

@component
class MetadataCleaner:
    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]):
        for doc in documents:
            # Remove internal Haystack keys and strictly ensure types for Chroma
            # Chroma supports: str, int, float, bool
            keys_to_remove = []
            for k, v in doc.meta.items():
                if k.startswith("_split"):
                    keys_to_remove.append(k)
                elif not isinstance(v, (str, int, float, bool)):
                    # Try to convert or just remove
                    keys_to_remove.append(k)
            
            for k in keys_to_remove:
                del doc.meta[k]
                
        return {"documents": documents}

@component
class PromptLogger:
    @component.output_types(prompt=str)
    def run(self, prompt: str):
        print(f"\n[DEBUG] FINAL LLM PROMPT:\n{prompt}\n")
        return {"prompt": prompt}

@component
class DocLogger:
    def __init__(self, name: str = "DocLogger"):
        self.name = name

    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]):
        print(f"\n[DEBUG] {self.name}: Received {len(documents)} documents.")
        if documents:
            print(f"[DEBUG] {self.name} Top 1 Content: {documents[0].content[:200]}...")
            print(f"[DEBUG] {self.name} Top 1 Score: {documents[0].score}")
        return {"documents": documents}

@component
class DeDuplicator:
    """Removes duplicate document chunks based on content hash."""
    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]):
        seen_content = set()
        unique_docs = []
        for doc in documents:
            content_hash = hash(doc.content)
            if content_hash not in seen_content:
                seen_content.add(content_hash)
                unique_docs.append(doc)
        print(f"[DEBUG] DeDuplicator: {len(documents)} -> {len(unique_docs)} unique documents.")
        return {"documents": unique_docs}



class RAGService:
    _instance = None
    
    # Configuration
    EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
    RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(RAGService, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        try:
            # Initialize OpenAI Client
            self.openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            
            # Initialize Document Stores
            # 1. ChromaDB (Dense Vectors)
            self.chroma_store = ChromaDocumentStore(persist_path=os.path.join(settings.BASE_DIR, "chroma_db"))
            
            # 2. InMemory (BM25) - Transient for hybrid search
            self.bm25_store = InMemoryDocumentStore()
            
            # Create Pipelines
            self.indexing_pipeline = self._create_indexing_pipeline()
            self.verification_pipeline = self._create_verification_pipeline()
            logger.info("RAGService initialized successfully.")
        except Exception as e:
            logger.critical(f"RAGService initialization failed: {e}")
            raise e

    def _create_indexing_pipeline(self):
        pipeline = Pipeline()
        
        # Components
        # store_full_path=True ensures metadata.file_path contains the full path for filtering
        pipeline.add_component("converter", PyPDFToDocument(store_full_path=True))
        pipeline.add_component("cleaner", DocumentCleaner())
        
        # Structure-Aware Chunking (Specialized for Tax/Legal)
        pipeline.add_component("splitter", DocumentSplitter(
            split_by="sentence", 
            split_length=4,      # Approx 1 paragraph/clause
            split_overlap=1      # Minimal overlap
        ))
        
        # Metadata Cleaner
        pipeline.add_component("meta_cleaner", MetadataCleaner())
        
        # Embedder (BAAI BGE Large)
        pipeline.add_component("embedder", SentenceTransformersDocumentEmbedder(
            model=self.EMBEDDING_MODEL
        ))
        
        # Writers (Dual Write)
        pipeline.add_component("writer_chroma", DocumentWriter(document_store=self.chroma_store))
        pipeline.add_component("writer_bm25", DocumentWriter(document_store=self.bm25_store))
        
        # Connections
        pipeline.connect("converter", "cleaner")
        pipeline.connect("cleaner", "splitter")
        pipeline.connect("splitter", "meta_cleaner")
        pipeline.connect("meta_cleaner", "embedder")
        pipeline.connect("embedder", "writer_chroma") 
        pipeline.connect("meta_cleaner", "writer_bm25")   
        
        return pipeline

    def _create_verification_pipeline(self):
        pipeline = Pipeline()
        
        # 1. Retrievers (Hybrid)
        # Use ChromaEmbeddingRetriever for vector search
        # top_k is lower since we filter to single document
        pipeline.add_component("retriever_chroma", ChromaEmbeddingRetriever(
            document_store=self.chroma_store, 
            top_k=10 
        ))
        pipeline.add_component("text_embedder", SentenceTransformersTextEmbedder(
            model=self.EMBEDDING_MODEL
        ))
        pipeline.add_component("retriever_bm25", InMemoryBM25Retriever(
            document_store=self.bm25_store, 
            top_k=10
        ))
        
        # 2. Fusion
        pipeline.add_component("joiner", DocumentJoiner(join_mode="reciprocal_rank_fusion"))
        
        # 2.5 Deduplication
        pipeline.add_component("deduplicator", DeDuplicator())
        
        # Loggers
        pipeline.add_component("log_retrieved", DocLogger("Post-Retrieval"))

        # 4. Generator
        template = """
        You are a highly strict Tax Document Verification Agent.
        
        Task: Analyze the provided context chunks to classify the document and verify if it is a valid Indian GST/Tax document.
        
        Context:
        {% for doc in documents %}
            {{ doc.content }}
        {% endfor %}
        
        Instructions:
        1. **Classification**:
           - If the document is a Resume, CV, Bio, or non-financial text, Set "is_tax_related": false.
           - If it is a generic receipt without GSTIN, Set "is_tax_related": false.
           - ONLY set true if it contains specific tax identifiers (GSTIN, PAN with tax context, Form 16, Challan).
           
        2. **Extraction** (Only if tax related):
           - Documents MUST have a GSTIN or PAN to be valid.
           - Extract: GSTIN, Date, Total Amount, Invoice Number.
           - If a field is missing, set it to null. DO NOT Hallucinate or invent numbers.
        
        Respond STRICTLY in this JSON structure:
        {
            "is_tax_related": boolean,
            "document_type": string (e.g., "GST Invoice", "ITR-V", "Challan", "Unknown"),
            "verification_details": {
                "gstin": string or null,
                "invoice_number": string or null,
                "date": string or null,
                "total_amount": string or null
            },
            "summary": string (Brief reason for classification or rejection)
        }
        """
        pipeline.add_component("prompt_builder", PromptBuilder(template=template, required_variables=["documents"]))
        pipeline.add_component("prompt_logger", PromptLogger())
        pipeline.add_component("llm", OpenAIGenerator(model="gpt-4o-mini", generation_kwargs={"response_format": {"type": "json_object"}}))
        
        # Connections
        pipeline.connect("text_embedder.embedding", "retriever_chroma.query_embedding")
        pipeline.connect("retriever_chroma", "joiner")
        pipeline.connect("retriever_bm25", "joiner")
        
        # Insert loggers
        pipeline.connect("joiner", "deduplicator")
        pipeline.connect("deduplicator", "log_retrieved")
        pipeline.connect("log_retrieved", "prompt_builder.documents")
        
        pipeline.connect("prompt_builder", "prompt_logger")
        pipeline.connect("prompt_logger", "llm")
        
        return pipeline

    def process_document(self, file_path: str) -> Dict[str, Any]:
        """
        Transactional workflow: Upload -> Verify/Extract -> Delete.
        """
        filename = os.path.basename(file_path)
        logger.info(f"Processing document: {filename}")
        
        try:
            # 1. Indexing
            logger.info("Step 1: Indexing...")
            idx_result = self.indexing_pipeline.run({"converter": {"sources": [file_path]}})
            
            # Check for empty document result
            # Note: idx_result typically enables access only to leaf components unless configured otherwise.
            # We rely on writer stats which are available.
            written_count = 0
            if "writer_chroma" in idx_result:
                written_count = idx_result["writer_chroma"]["documents_written"]
                print(f"[DEBUG] Documents written to Chroma: {written_count}")

            # Debug: Print metadata from one of the stored documents
            if self.bm25_store.count_documents() > 0:
                sample_docs = self.bm25_store.filter_documents()
                if sample_docs:
                    print(f"[DEBUG] Sample document metadata keys: {list(sample_docs[0].meta.keys())}")
                    print(f"[DEBUG] Sample document metadata: {sample_docs[0].meta}")

            if written_count == 0:
                 raise ValueError("Text extraction/indexing failed. No chunks written to DB.")


            
            # 2. Verification / Extraction
            logger.info("Step 2: Verification...")
            # Use keywords to maximize retrieval recall
            extraction_query = "GSTIN Invoice Date Total Amount Tax Registration Certificate PAN"
            
            # Filter to only retrieve chunks from THIS document
            # With store_full_path=True, meta.file_path now contains the full path
            file_filter = {
                "operator": "==",
                "field": "meta.file_path",
                "value": file_path
            }
            
            result = self.verification_pipeline.run({
                "text_embedder": {"text": extraction_query},
                "retriever_chroma": {"filters": file_filter},
                "retriever_bm25": {"query": extraction_query, "filters": file_filter},
            })
            

            
            llm_response = result["llm"]["replies"][0]
            print(f"\n[DEBUG] LLM Raw Response:\n{llm_response}\n")
            try:
                parsed_response = json.loads(llm_response)
            except json.JSONDecodeError:
                parsed_response = {"error": "Failed to parse JSON response", "raw": llm_response}
            
            return parsed_response
            
        except Exception as e:
            logger.error(f"Error processing document {filename}: {e}")
            return {"error": str(e)}
            
        finally:
            # 3. Cleanup (Always delete)
            logger.info("Step 3: Cleanup...")
            self.delete_document(file_path)

    def delete_document(self, file_path: str):
        """
        Deletes document from stores using metadata filter.
        Robust implementation for different store versions.
        """
        # Strict filter format for Haystack 2.0
        filter_dict = {
            "operator": "==",
            "field": "meta.file_path",
            "value": file_path
        }
        
        # 1. Delete from Chroma
        try:
            if hasattr(self.chroma_store, "filter_documents"):
                docs = self.chroma_store.filter_documents(filter_dict)
                ids = [d.id for d in docs]
                if ids:
                    self.chroma_store.delete_documents(ids)
                    logger.info(f"Deleted {len(ids)} chunks from Chroma for {file_path}")
        except Exception as e:
            logger.error(f"Chroma deletion error: {e}")

        # 2. Delete from BM25 (InMemory)
        try:
            # InMemoryDocumentStore
            docs = self.bm25_store.filter_documents(filter_dict)
            ids = [d.id for d in docs]
            if ids:
                self.bm25_store.delete_documents(ids)
                logger.info(f"Deleted {len(ids)} chunks from BM25 for {file_path}")
        except Exception as e:
            logger.error(f"BM25 deletion error: {e}")
