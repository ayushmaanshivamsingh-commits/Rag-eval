import json

from pypdf import PdfReader

chunks = []
for page_no, page in enumerate(PdfReader("notes.pdf").pages, start=1):
    text = page.extract_text() or ""
    for i in range(0, len(text), 400):
        chunks.append({"page": page_no, "text": text[i:i+500]})

print("Total chunks:", len(chunks))
if chunks:
    print(chunks[0])

from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)

def search(question, k=3):
    q = model.encode(question, normalize_embeddings=True)
    scores = vectors @ q
    top = scores.argsort()[::-1][:k]
    return [(float(scores[i]), chunks[i]) for i in top]

with open("tests.json", encoding="utf-8") as tests_file:
    tests = json.load(tests_file)

for k in [1, 3, 5]:
    hits = 0
    for test in tests:
        question = test["question"]
        expected = test["expected"]
        texts = [c["text"].lower().replace("\n", " ") for _, c in search(question, k)]
        found = any(expected in t for t in texts)
        hits += found
        if not found:
            print(f"MISS (k={k}): {question}")
    print(f"Hit@{k}: {hits}/{len(tests)}")
