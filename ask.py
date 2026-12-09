import os
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("No API key found. Is GEMINI_API_KEY in your .env?")
    exit()
client = genai.Client(api_key=api_key)
MODEL = "gemini-3.5-flash-lite"

chroma = chromadb.PersistentClient(path="./chroma_db")
collection = chroma.get_or_create_collection(name="apple_products")


def retrieve(question, n_results=3):
    """Find the closest chunks AND their product tags."""
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    query_vector = result.embeddings[0].values

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    return results["documents"][0], results["metadatas"][0], results["distances"][0]


def answer(question):
    """Find labeled chunks, hand them to Gemini, return its answer."""
    docs, tags, distances = retrieve(question)

    print("\n[chunks used]")
    for tag, dist in zip(tags, distances):
        print(f"  - {tag['product']}  (distance {dist:.3f})")

    context = "\n\n---\n\n".join(docs)

    system_instruction = f"""You help people in Pakistan choose an iPhone or MacBook.
You are not Apple and not affiliated with Apple.

Below are excerpts from Apple's spec pages. Each one starts with "Product: <name>".

Rules:
- Answer ONLY from the excerpts.
- Use only excerpts about the product the user asked about. Ignore excerpts about other products.
- If the answer is not in the excerpts, say: "That's not in my documents."
- If asked about non-Apple products, say you can only help with Apple products.
- Never guess Pakistani prices or PTA tax.
- Keep the answer short and clear.
- End with one line: "Source: <product name of the excerpt you used>".

EXCERPTS:
{context}
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=question,
        config=types.GenerateContentConfig(system_instruction=system_instruction),
    )
    return response.text


print("Apple Buying Helper (unofficial). Type 'exit' to quit.\n")

while True:
    question = input("You: ").strip()

    if question.lower() == "exit":
        print("Bye Ali.")
        break

    if not question:
        continue

    try:
        print("\nAI:", answer(question), "\n")
    except Exception as error:
        print("Sorry, something went wrong. Please try again.")
        print("[debug]", type(error).__name__, "-", error, "\n")