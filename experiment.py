import json

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


chunk_settings = [(300, 50), (500, 100), (800, 150)]

with open("tests.json", encoding="utf-8") as tests_file:
    tests = json.load(tests_file)

model = SentenceTransformer("all-MiniLM-L6-v2")

for chunk_size, overlap in chunk_settings:
    chunks = []
    step = chunk_size - overlap

    for page_no, page in enumerate(PdfReader("notes.pdf").pages, start=1):
        text = page.extract_text() or ""
        for start in range(0, len(text), step):
            chunks.append({"page": page_no, "text": text[start:start + chunk_size]})

    vectors = model.encode([chunk["text"] for chunk in chunks], normalize_embeddings=True)

    print(f"\nChunk size: {chunk_size}, overlap: {overlap}")
    for k in [1, 3, 5]:
        hits = 0
        misses = []
        for test in tests:
            question = test["question"]
            expected = test["expected"]
            query_vector = model.encode(question, normalize_embeddings=True)
            scores = vectors @ query_vector
            top = scores.argsort()[::-1][:k]
            texts = [
                chunks[index]["text"].lower().replace("\n", " ")
                for index in top
            ]
            if any(expected in text for text in texts):
                hits += 1
            else:
                misses.append(question)

        print(f"Hit@{k}: {hits}/{len(tests)}")
        if misses:
            for question in misses:
                print(f"MISS (k={k}): {question}")
        else:
            print(f"MISS (k={k}): none")
