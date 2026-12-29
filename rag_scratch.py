import os, json, time, sys
import numpy as np
from pypdf import PdfReader
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL ="gemini-3.5-flash-lite"

def load_pdf(path):
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": i, "text": text})
    return pages

def split_text(text,chunk_size=800,overlap=150):
    chunks=[]
    start=0
    while start<len(text):
        end=start+chunk_size
        chunk=text[start:end]
        chunks.append(chunk)
        start+=chunk_size-overlap    # move forward, but step back by 'overlap'
    return chunks

def build_chunks(pages):
    all_chunks = []
    for p in pages:
        for c in split_text(p["text"]):
            if c.strip():
                all_chunks.append({"page": p["page"], "text": c})
    return all_chunks

def embed_texts(texts, task_type):
    vectors = []
    for i in range(0, len(texts), 20):          # small batches
        batch = texts[i:i+20]
        res = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend([e.values for e in res.embeddings])
        time.sleep(1)                            # avoid free-tier rate limits
    return np.array(vectors, dtype=np.float32)

def build_index(pdf_path, index_path="index"):
    chunks = build_chunks(load_pdf(pdf_path))
    vectors = embed_texts([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    np.save(index_path + "_vectors.npy", vectors)
    with open(index_path + "_chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    print(f"Saved {len(chunks)} chunks")

def load_index(index_path="index"):
    vectors = np.load(index_path + "_vectors.npy")
    with open(index_path + "_chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)
    return vectors, chunks

def cosine_scores(query_vec, matrix):
    q = query_vec / np.linalg.norm(query_vec)
    m = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    return m @ q

def retrieve(question, vectors, chunks, k=4):
    qv = embed_texts([question], "RETRIEVAL_QUERY")[0]
    scores = cosine_scores(qv, vectors)
    top = np.argsort(scores)[::-1][:k]       # indexes of the k best scores
    return [{**chunks[i], "score": float(scores[i])} for i in top]

def answer(question, retrieved):
    context = "\n\n".join(f"[Page {r['page']}]\n{r['text']}" for r in retrieved)
    prompt = f"""You are a helpful assistant. Answer the question using ONLY the context below.
    If the answer is not in the context, say "I couldn't find this in the document."
    Mention the page numbers you used.

    Context:
    {context}

    Question: {question}"""
    resp = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
    return resp.text

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "build":
        build_index(sys.argv[2])
    else:
        vectors, chunks = load_index()
        print("Ask questions about your PDF. Type 'exit' to quit.")
        while True:
            q = input("\nYou: ")
            if q.lower() in ("exit", "quit"):
                break
            hits = retrieve(q, vectors, chunks)
            print("\n[Retrieved pages:", [h["page"] for h in hits], "]")
            print("\nBot:", answer(q, hits))
