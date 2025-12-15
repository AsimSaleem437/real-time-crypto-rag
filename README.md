# 🧠 Real-Time Crypto RAG Analyst

An AI-powered **real-time Bitcoin market analysis system** built using **Retrieval-Augmented Generation (RAG)**.  
The system ingests **live market data**, retrieves **relevant crypto news using vector search**, and generates **BUY / SELL / HOLD** recommendations using an LLM with a fallback reasoning engine.

---

## 🚀 Features

- 📡 **Live Market Data Ingestion**
  - Binance WebSocket for real-time BTC trades
  - CoinGecko snapshots for market context

- 🔎 **Semantic News Retrieval**
  - News embedded using Sentence Transformers
  - FAISS-based vector similarity search

- 🧠 **RAG-Based Decision Making**
  - Combines live prices + retrieved news
  - Generates concise market recommendations

- 🛡️ **LLM Fallback Logic**
  - Rule-based reasoning when LLM is unavailable
  - Ensures uninterrupted decision output

---

## 🏗️ Architecture Overview
Live Data (Binance / CoinGecko)
↓
Snapshot Store
↓
Vector Store (FAISS)
↓
Relevant News
↓
Prompt Builder
↓
LLM / Fallback Logic
↓
BUY / SELL / HOLD


---

## 🛠️ Tech Stack

- **Python**
- **Sentence Transformers**
- **FAISS**
- **LLMs (API-based)**
- **WebSockets**
- **NumPy**
- **Pickle / JSON**
- **Virtual Environment (venv)**

---

## 📂 Project Structure
rag-bitcoin/
│
├── ingest_live.py # Live market data ingestion
├── rag_agent.py # RAG decision pipeline
├── vector_store.py # FAISS vector store
├── faiss_index.bin # Stored vector index
├── meta.pkl # Metadata for vectors
├── requirements.txt
├── README.md
└── venv/


---

## ▶️ How to Run

### 1️⃣ Create virtual environment
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate


pip install -r requirements.txt

python ingest_live.py

python rag_agent.py


