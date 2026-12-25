# FinBase Customer Support Assistant (RAG)

## Run
1. Copy sample_1.pdf to sample_6.pdf into `data/`.
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add a Gemini API key (Google AI Studio).
4. `python ingest.py`, then `uvicorn main:app --reload`, open http://127.0.0.1:8000
5. Evaluate: `python eval/evaluate.py`

## Architecture
PDFs -> PyMuPDF (text + tables) -> section-aware chunks (700 chars, 100 overlap)
-> all-MiniLM-L6-v2 -> ChromaDB (cosine) -> top 4 above threshold -> Gemini -> answer + citations

## Choices and trade-offs
- MiniLM: free, local, small. Chroma: persistent, stores metadata.
- Refusal in two layers: distance threshold, then prompt instruction.
- Citations come from stored metadata, not from model-written text.
- Follow-ups add the previous question to the search (simple, can drift on topic changes).

## API
`POST /api/chat` with `{"question": "...", "history": []}` returns `answer`, `sources`, `grounded`. Docs at `/docs`.

## Deploy (Render web service)
Build: `pip install -r requirements.txt && python ingest.py`
Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`
Set `GEMINI_API_KEY` in the dashboard. Commit the PDFs in `data/`.

## Evaluation results
Add your measured output here. Verify each expected value against the PDFs first.

## Limitations
No hybrid search or reranking; keyword-based correctness check; heading detection may need tuning.
