# RAG + Eval Layer

Retrieval over a PDF, with measured evaluation.

## Done
- PDF text extraction and chunking
- Embedding search (all-MiniLM-L6-v2)
- Retrieval eval on 23 test questions (`tests.json`)
- Chunk size experiment (`experiment.py`)

## Results

| Chunk / overlap | Hit@1 | Hit@3 | Hit@5 |
|---|---|---|---|
| 300 / 50 | 10/23 | 14/23 | 18/23 |
| 500 / 100 | 12/23 | 19/23 | 21/23 |
| 800 / 150 | 14/23 | 20/23 | 22/23 |

Current choice: 500 / 100 with top 5 chunks.

## Limitations
- Small test set from a single 5-page PDF
- Keyword-based hit check
- Most test questions were drafted with AI help

## Next
- LLM answers with page numbers
- Answer evaluation, including "I don't know" cases
- Simple UI

## Run
```
pip install -r requirements.txt
```
Add your PDF as `notes.pdf`, then:
```
python app.py
python experiment.py
```
The test questions are written for my notes, so change `tests.json` for another PDF.