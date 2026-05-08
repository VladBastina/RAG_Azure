# AzureRAG - Cheapest Viable RAG on Azure

A minimal-cost RAG (Retrieval-Augmented Generation) implementation on Azure using FAISS instead of Azure AI Search.

## Architecture

```
Blob Storage (docs + embeddings)
        ↓
Container App (API)
  - FAISS / in-memory search
  - RAG logic
        ↓
Azure OpenAI
        ↓
Static Web App (frontend)
```

## Stack

| Component | Technology |
|-----------|------------|
| Backend | FastAPI (Python) |
| Vector Search | FAISS |
| Storage | Azure Blob Storage |
| LLM | Azure OpenAI |
| Frontend | React + TypeScript |
| Hosting | Azure Container Apps + Static Web Apps |

## Cost Estimate

- **Fixed:** ~$10–30/month (Blob Storage, Static Web Apps, Container Apps)
- **Variable:** $20–300/month (Azure OpenAI based on usage)
- **Total:** ~$30–150/month for low-medium usage

## Getting Started

```bash
# Backend
cd backend
pip install -r requirements.txt
uvicorn src.main:app --reload

# Frontend
cd frontend
npm install
npm run dev
```

## Project Structure

```
AzureRAG/
├── backend/          # FastAPI backend
├── frontend/         # React frontend
├── infrastructure/   # Azure deployment (Bicep/Terraform)
├── scripts/          # Utility scripts
├── docs/            # Documentation
└── data/            # Local data (gitignored)
```
