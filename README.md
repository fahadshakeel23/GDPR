📌 Project Overview
This project implements a Retrieval-Augmented Generation (RAG) system over the General Data Protection Regulation (GDPR) corpus.
The system retrieves relevant GDPR articles and generates grounded answers to user queries using a combination of:
Keyword-based retrieval (BM25)
Semantic search (vector embeddings)
Hybrid retrieval (combining both)


🎯 Objective
The goal of this project is to:
Build an end-to-end legal document QA system
Compare different retrieval techniques
Evaluate retrieval performance using Hit@K
Provide explainable answers based on actual GDPR text


🏗️ System Architecture
Data Ingestion → Preprocessing → Chunking → Retrieval → QA → Evaluation


Components:
Ingestion
Downloads GDPR from EUR-Lex
Extracts structured articles
Preprocessing
Cleans and formats text
Stores articles in JSON
Chunking
Splits articles into smaller chunks
Preserves article metadata
Retrieval Methods
BM25 → keyword-based matching
Vector Search → semantic similarity using embeddings
Hybrid Retrieval → combines both scores
QA Pipeline
Retrieves top relevant chunks
Generates extractive answers from GDPR text
Evaluation
Uses Hit@5 to measure retrieval accuracy



📂 Project Structure
gdpr_rag_assessment/
│
├── data/
│   ├── raw/                # Raw GDPR HTML
│   ├── processed/          # Articles & chunks JSON
│   └── chroma_db/          # Vector database
│
├── src/
│   ├── ingestion.py
│   ├── preprocessing.py
│   ├── chunking.py
│   ├── bm25_retriever.py
│   ├── embeddings.py
│   ├── vector_retriever.py
│   ├── hybrid_retriever.py
│   ├── qa_pipeline.py
│   └── evaluation.py
│
├── requirements.txt
├── .env
└── README.md


⚙️ Installation
1. Create virtual environment
python -m venv venv
source venv/bin/activate
2. Install dependencies
pip install -r requirements.txt


▶️ How to Run
Run the pipeline step-by-step:
python src/ingestion.py
python src/preprocessing.py
python src/chunking.py
python src/bm25_retriever.py
python src/embeddings.py
python src/vector_retriever.py
python src/hybrid_retriever.py
python src/qa_pipeline.py
python src/evaluation.py

📓 Notebook Analysis
The project includes notebooks for explanation and experimentation:
1. 01_data_preparation.ipynb
Data ingestion and preprocessing walkthrough
GDPR structure exploration
2. 02_chunking_and_retrieval.ipynb
Chunking strategy explanation
BM25 vs Vector vs Hybrid comparison
3. 03_qa_pipeline.ipynb
End-to-end QA system demonstration
Final outputs and evaluation insights


🔍 Retrieval Methods Explained
1. BM25
Keyword-based search
Works well for exact legal terms
2. Vector Search
Uses embeddings for semantic similarity
Handles natural language queries better
3. Hybrid Retrieval
Combines BM25 + vector scores
Provides the most balanced results


📊 Evaluation
Metric Used:
Hit@5 → Checks if correct article appears in top 5 results
Results:
Method	Hit@5
BM25	0.80
Vector	0.80
Hybrid	0.80


💡 Key Insights
BM25 performs well for exact legal queries
Vector search works better for semantic queries
Hybrid retrieval provides most reliable performance
Some queries require multiple articles (e.g., consent → Articles 4 & 7)


⚠️ Limitations
Answers are extractive, not fully generated
Some concepts span multiple GDPR articles
Comparative queries (e.g., CCPA vs GDPR) are not supported
No reranking model used

🚀 Future Improvements
Add cross-encoder reranking
Improve answer synthesis across multiple articles
Extend dataset to include other privacy laws
Build a UI for interactive querying
Add conversational memory

📌 Example Query
Query:
What is the maximum fine for a GDPR violation?

Answer:
The maximum fine under GDPR (Article 83) can be:
Up to €20 million, or
4% of global annual turnover, whichever is higher

🧠 Technologies Used
Python
LangChain
ChromaDB
Sentence Transformers
BM25 (rank-bm25)
NumPy, Pandas# GDPR
