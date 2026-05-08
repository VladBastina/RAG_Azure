@echo off
set EMBEDDING_PROVIDER=multimodal
set MULTIMODAL_DEVICE=cuda
REM Set your Hugging Face token here if using gated models
REM set HF_TOKEN=your_token_here
python test_chunking_embeddings.py
