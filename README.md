<<<<<<< HEAD
# TEAR Backend - Token-Efficient Adaptive Retrieval for Scalable RAG

## Overview
This is the backend for the **TEAR (Token-Efficient Adaptive Retrieval)** system. TEAR is a state-of-the-art RAG (Retrieval-Augmented Generation) pipeline designed for scalability and efficiency. It optimizes token usage by adaptively selecting the most relevant context based on query complexity.

**Frontend Repository**: [Token-Efficient-Adaptive-Retrieval-for-Scalable-RAG-Frontend](https://github.com/Mokshasai0108/Token-Efficient-Adaptive-Retrieval-for-Scalable-RAG-Frontend)


## Key Features
- **Adaptive Retrieval**: Dynamically adjusts retrieval parameters (like `k`) based on query complexity.
- **Query Routing**: Intelligently routes simple queries directly to the LLM to bypass expensive retrieval steps.
- **Hybrid Search**: Combines dense (FAISS) and sparse (BM25) retrieval for better accuracy.
- **Context Compression**: Optimizes context windows to fit within token budgets while maintaining semantic integrity.
- **Feedback Loop**: Self-correcting generation phase for high-quality answers.
- **FastAPI Integration**: Robust REST API for easy frontend and dashboard integration.

## Tech Stack
- **Framework**: FastAPI
- **LLM**: Llama-3-8B-Instruct (via HuggingFace/Transformers)
- **Vector Database**: FAISS / ChromaDB
- **Retrieval**: BM25 + FAISS
- **Embeddings**: Sentence-Transformers (`all-MiniLM-L6-v2`)
- **Quantization**: BitsAndBytes (4-bit)

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/Mokshasai0108/Token-Efficient-Adaptive-Retrieval-for-Scalable-RAG-Backend.git
cd Token-Efficient-Adaptive-Retrieval-for-Scalable-RAG-Backend
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory:
```env
HF_TOKEN=your_huggingface_token_here
```

### 5. Build the Index
To index the datasets (SQuAD, TriviaQA, etc.):
```bash
python build_index.py
```

### 6. Run the API
```bash
python api.py
```
The API will be available at `http://localhost:8000`. You can access the Swagger UI at `http://localhost:8000/docs`.

## API Endpoints
- `POST /api/query`: Run the full TEAR pipeline.
- `GET /api/stream`: Streaming response for queries.
- `POST /api/index`: Trigger dataset indexing.
- `GET /api/status`: Check system status.
- `GET /api/stats`: Get live pipeline statistics.
- `POST /api/evaluate`: Run evaluation on custom datasets.

## Project Structure
- `api.py`: FastAPI server and endpoints.
- `pipeline.py`: Core logic for the TEAR pipeline orchestrator.
- `modules/`: Modular components (retriever, reranker, compressor, router, etc.).
- `config.py`: Centralized configuration management.
- `data/`: Local storage for datasets and indices (git-ignored).
- `results/`: Evaluation results and statistics.

## License
MIT License
=======
# Token-Efficient-Adaptive-Retrieval-for-Scalable-RAG-Backend
TEAR is a novel Retrieval-Augmented Generation (RAG) framework designed to maximize answer quality while minimizing token usage and latency. Unlike traditional RAG systems that retrieve a fixed number of documents, TEAR dynamically adapts retrieval, filtering, and context construction based on query complexity.
>>>>>>> 10ed74cafd44c9b7471206d8443cd953fb0868db
