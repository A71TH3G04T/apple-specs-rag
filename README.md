# Apple Specs RAG (work in progress)

A "chat with your docs" assistant for people deciding which iPhone or MacBook to buy. It will answer questions from Apple's spec pages only, and refuse anything that isn't about these products.

This is my second RAG project, after [hvac-rag-bot](https://github.com/A71TH3G04T/hvac-rag-bot). The new idea here is metadata: every chunk is tagged with the product it came from, so later searches can be filtered by product.

## Status

- [x] Load every `.txt` file in `docs/`
- [x] Chunk each file line by line, up to 800 characters per chunk
- [x] Start every chunk with `Product: <name>` so the product survives chunking
- [x] Embed all chunks with `gemini-embedding-001` (task type `RETRIEVAL_DOCUMENT`)
- [x] Store them in ChromaDB with a `product` metadata tag
- [ ] Question answering: embed the question, retrieve, answer with Gemini
- [ ] Filter by product when the question names one
- [ ] Refuse questions that aren't about Apple products

## Run what's there

```
pip install -r requirements.txt
```

Put your Gemini API key in a file called `.env`:

```
GEMINI_API_KEY=your_key_here
```

Add spec files to `docs/` (see below), then:

```
python load_docs.py
```

It prints how many chunks each product produced, stores them in `./chroma_db`, and shows the product tag of one stored chunk as a check.

## The docs folder

`docs/faq.txt` is my own note for buyers in Pakistan, for example that local prices differ from Apple's US prices.

The product spec files aren't included, because their text comes from Apple's website. To add one, copy the text of a product's tech specs page into `docs/<product name>.txt`, for example `docs/iphone 17.txt`. The file name becomes the product tag.

## Built with

Python, the Gemini API (`google-genai`), ChromaDB and `python-dotenv`.
