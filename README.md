# GST Document Verification RAG Classifier

A powerful AI-driven RAG (Retrieval-Augmented Generation) application built with Django and Haystack 2.0. This specialized agent is designed to verify and classify Indian GST/Tax documents with high precision using a hybrid retrieval strategy.

## 🚀 Features

- **Hybrid Retrieval System**: Combines semantic (vector) search via ChromaDB and keyword search (BM25) for maximum accuracy.
- **Strict Classification**: Uses GPT-4o-mini as a "Strict Judge" to distinguish between tax documents, resumes, and generic receipts.
- **Field-Level Extraction**: Automatically extracts GSTIN, Invoice Number, Date, and Total Amount using structured JSON output.
- **Data Privacy**: Implements a transactional workflow—documents are indexed, verified, and immediately purged from the vector store to ensure data isolation.
- **Modern UI**: A sleek, dark-themed dashboard built with Django templates and modern CSS.

## 🛠️ Tech Stack

- **Backend**: Django
- **RAG Framework**: [Haystack 2.0](https://haystack.deepset.ai/)
- **Vector Database**: [ChromaDB](https://www.trychroma.com/)
- **Embeddings**: `BAAI/bge-large-en-v1.5` (via Sentence Transformers)
- **LLM**: OpenAI GPT-4o-mini
- **PDF Processing**: PyPDF

## 📦 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Saransh-aggarwal/RAG-classifier.git
   cd RAG-classifier
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up Environment Variables**:
   Create a `.env` file in the root directory:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   DEBUG=True
   ```

5. **Run Migrations**:
   ```bash
   python manage.py migrate
   ```

6. **Start the Server**:
   ```bash
   python manage.py runserver
   ```

## 🔍 How it Works

1. **Indexing**: Uploaded PDFs are cleaned, split into semantic chunks, and dual-written to ChromaDB (vector) and an In-Memory store (BM25).
2. **Retrieval**: When verifying, the system queries both stores simultaneously and merges results using **Reciprocal Rank Fusion (RRF)**.
3. **Verification**: The LLM analyzes the context chunks and provides a JSON verdict based on strict tax-related rules.
4. **Purge**: Chunks are deleted immediately after processing to maintain document isolation.

## 📸 Screenshots

![Dashboard Screenshot](Screenshot/Rag-Classifier.png)

---
*Developed for intelligent tax document processing and verification.*
