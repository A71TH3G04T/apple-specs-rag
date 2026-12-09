import os
import chromadb                          # NEW
from dotenv import load_dotenv           # NEW
from google import genai                 # NEW
from google.genai import types           # NEW

DOCS_FOLDER = "docs"
CHUNK_SIZE = 800

# ---------- NEW: connect to Gemini ----------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("No API key found. Is GEMINI_API_KEY in your .env?")
    exit()
client = genai.Client(api_key=api_key)


def chunk_text(text):
    """Group lines into chunks of up to CHUNK_SIZE characters."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    chunks = []
    current = ""
    for line in lines:
        if len(current) + len(line) + 1 > CHUNK_SIZE and current:
            chunks.append(current)
            current = line
        else:
            current = current + "\n" + line if current else line
    if current:
        chunks.append(current)
    return chunks


# ---------- 1. READ + CHUNK + LABEL ----------
all_chunks = []

for filename in sorted(os.listdir(DOCS_FOLDER)):
    if not filename.endswith(".txt"):
        continue

    path = os.path.join(DOCS_FOLDER, filename)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    product = filename.replace(".txt", "")
    pieces = chunk_text(text)

    for piece in pieces:
        all_chunks.append({
            "product": product,
            "text": f"Product: {product}\n{piece}",
        })

    print(f"{product:15} → {len(pieces)} chunks")

print("total chunks:", len(all_chunks))


# ---------- NEW: 2. EMBED ALL CHUNKS ----------
texts = [c["text"] for c in all_chunks]

result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=texts,
    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
)
vectors = [e.values for e in result.embeddings]
print("vectors made:", len(vectors))


# ---------- NEW: 3. STORE IN CHROMA, WITH TAGS ----------
chroma = chromadb.PersistentClient(path="./chroma_db")
collection = chroma.get_or_create_collection(name="apple_products")

ids = [f"chunk{i}" for i in range(len(all_chunks))]
metadatas = [{"product": c["product"]} for c in all_chunks]

collection.upsert(
    ids=ids,
    documents=texts,
    embeddings=vectors,
    metadatas=metadatas,
)
print("stored in Chroma:", collection.count())

# peek at one stored chunk's tag
sample = collection.get(ids=["chunk5"], include=["metadatas"])
print("chunk5 tag:", sample["metadatas"][0])