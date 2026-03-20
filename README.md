# credible

Pydantic-first document extraction using an LLM.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[pdf]"
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`.

## CLI

Extract from a text file:

```bash
credible-extract extract --input ./your_doc.txt
```

Extract from a PDF (requires `pip install -e ".[pdf]"`):

```bash
credible-extract extract --input ./your_doc.pdf
```

## Upload Server (PDF + document type dropdown)

Start the server:

```bash
credible-extract serve --host 127.0.0.1 --port 8000
```

Then open:

- `http://127.0.0.1:8000/`

## Library usage

```python
from credible_ai_extract.backend.extract import extract_commercial_lease

doc_text = "…lease text…"
lease = extract_commercial_lease(doc_text)
print(lease.model_dump())
```