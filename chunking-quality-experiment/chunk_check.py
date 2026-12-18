"""Check which required evidence a chunking strategy retrieves.

Runs locally with an in-memory Qdrant collection.
    pip install qdrant-client==1.20.0 fastembed==0.8.0
"""

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

PROCEDURE = "A complete export includes settings, documents, and attached files. Pause edits, export the project, and check the archive."
EXCEPTION = "Linked files appear as references in the archive. Download linked files separately before sharing a full copy."
BILLING = "Open Billing to find your invoices."
QUESTION = "How do I share a complete export?"
BUDGET = 30  # words of retrieved text, the same for every split

words = f"{PROCEDURE} {EXCEPTION} {BILLING}".split()
n1, n2 = len(PROCEDURE.split()), len(EXCEPTION.split())
required = {"procedure": range(0, n1), "exception": range(n1, n1 + n2)}

# Each chunk is a (start, end) range of word positions in the source.
splits = {
    "fixed 12 words": [(i, min(i + 12, len(words))) for i in range(0, len(words), 12)],
    "paragraphs": [(0, n1), (n1, n1 + n2), (n1 + n2, len(words))],
}

model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
client = QdrantClient(":memory:")
query = next(iter(model.embed([QUESTION])))

for name, spans in splits.items():
    texts = [" ".join(words[a:b]) for a, b in spans]
    client.create_collection(
        name, vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
    )
    client.upload_collection(
        name,
        vectors=list(model.embed(texts)),
        payload=[{"start": a, "end": b} for a, b in spans],
    )
    hits = client.query_points(name, query=query, limit=len(spans)).points

    kept, used = set(), 0
    for hit in hits:  # fill the budget with whole chunks, best match first
        start, end = hit.payload["start"], hit.payload["end"]
        if used + end - start <= BUDGET:
            kept.update(range(start, end))
            used += end - start

    print(f"{name}: {used} of {BUDGET} words retrieved")
    for label, positions in required.items():
        missing = [words[i] for i in positions if i not in kept]
        print(f"  {label}: {'complete' if not missing else 'missing ' + ' '.join(missing)}")
