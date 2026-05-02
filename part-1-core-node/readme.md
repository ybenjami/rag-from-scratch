# RAG From Scratch — Part 1: Building a Basic Node.js RAG Pipeline

> **Tutorial Series:** _RAG From Scratch_ | **Part 1 of 5**
> A ground-up, dependency-light exploration of Retrieval-Augmented Generation using Node.js and the OpenAI API.

---

## What Is RAG?

**Retrieval-Augmented Generation (RAG)** is a pattern for making Large Language Models (LLMs) smarter about _your_ data without retraining them.

Out of the box, an LLM only knows what it was trained on. If you ask it a question about a private document, an internal knowledge base, or any information that post-dates its training cutoff, it will hallucinate or simply say it doesn't know. RAG solves this by giving the model _relevant context at query time_.

The idea is deceptively simple: instead of feeding the entire document to the model on every request (expensive and often impossible due to context limits), you:

1. **Pre-process** your documents into small, searchable chunks.
2. **Embed** those chunks — turning text into numeric vectors that capture semantic meaning.
3. **Store** those vectors in a searchable store.
4. At query time, **embed the user's question** the same way, then **retrieve** the chunks most similar to the question.
5. **Inject** only those relevant chunks as context into the prompt, and let the LLM answer.

This three-phase lifecycle is often summarised as: **Index → Retrieve → Generate**.

---

## Why "From Scratch"?

Frameworks like LangChain and LlamaIndex are powerful, but they abstract away the mechanics that matter most when you're learning. In this series we build every piece by hand so you can see _exactly_ what is happening at each step:

| Step         | What you'll understand                                      |
| ------------ | ----------------------------------------------------------- |
| Chunking     | Why document size matters and how overlap preserves context |
| Embeddings   | What a vector actually is and why cosine similarity works   |
| Vector store | How retrieval works without a dedicated database            |
| Prompting    | How context is injected and why the prompt boundary matters |

No magic. No hidden abstractions.

---

## What This Demo Does

This demo answers a natural-language question about a plain text document — completely from scratch — in five explicit steps:

```
document.txt  ──►  chunk  ──►  embed  ──►  vector store
                                                │
                                 question ──►  embed
                                                │
                                         cosine similarity
                                                │
                                    top-K relevant chunks
                                                │
                                   LLM prompt (context + question)
                                                │
                                            answer ✓
```

The document (`document.txt`) contains a short company description for **Aionic**. The hardcoded question is:

> _"What does Aionic focus on?"_

The app retrieves the most semantically relevant chunks of that document and feeds them to **GPT-4.1 Mini**, which answers using only the provided context.

---

## Architecture

```mermaid
flowchart TD
    A[Document] --> B[Split into chunks]
    B --> C[Create embeddings]
    C --> D[Store vectors]
    E[User question] --> F[Create question embedding]
    F --> G[Find similar chunks\n cosine similarity]
    D --> G
    G --> H[Send context + question to LLM]
    H --> I[Answer]
```

> The full diagram source lives in [node-rag-demo/details/architecture.mmd](node-rag-demo/details/architecture.mmd).

---

## Project Structure

```
node-rag-demo/
├── index.js            # Orchestrator — ties every step together
├── document.txt        # The "knowledge base" (plain text)
├── package.json
├── .env                # Your OPENAI_API_KEY goes here (not committed)
├── details/
│   └── architecture.mmd  # Mermaid diagram source
└── rag/
    └── rag-utils.js    # All RAG primitives: chunking, embedding, retrieval
```

---

## Core Concepts Explained

### 1. Chunking

LLMs have a finite context window. You also don't want to pay to embed (or retrieve) more text than necessary. Chunking splits the source document into overlapping windows of characters:

```js
// rag/rag-utils.js
export function chunkText(text, chunkSize = 500, overlap = 100) { ... }
```

- **`chunkSize`** — how many characters per chunk (default 500).
- **`overlap`** — how many characters to repeat between consecutive chunks (default 100). Overlap prevents a sentence from being cut in an awkward place and losing meaning at the boundary.

### 2. Embeddings

An **embedding** converts a piece of text into a dense numeric vector (an array of floating-point numbers). Texts with similar meaning produce vectors that point in similar directions in that high-dimensional space.

This demo uses OpenAI's `text-embedding-3-small` model, which outputs 1 536-dimensional vectors:

```js
export async function createEmbedding(text) {
  const response = await openai.embeddings.create({
    model: "text-embedding-3-small",
    input: text,
  });
  return response.data[0].embedding; // float[]
}
```

Both document chunks _and_ the user question are embedded with the same model, which is what makes them comparable.

### 3. Vector Store (In-Memory)

In a production system you would use a dedicated vector database (Pinecone, pgvector, Weaviate, etc.). Here we use a plain JavaScript array — the simplest possible vector store:

```js
const vectorStore = [
  { text: "chunk text ...", embedding: [0.023, -0.11, ...] },
  ...
];
```

This makes the mechanics completely transparent: the store is just data.

### 4. Cosine Similarity

To find which stored chunks are most relevant to the question, we measure the **cosine similarity** between the question embedding and every chunk embedding:

$$\text{similarity}(A, B) = \frac{A \cdot B}{\|A\| \cdot \|B\|}$$

A result of `1.0` means identical direction (perfectly similar); `0.0` means orthogonal (unrelated). We sort all chunks by this score and take the top K (default 3).

```js
export function cosineSimilarity(a, b) { ... }
```

### 5. Generation

The top-K chunks are joined and injected into a prompt alongside the question. The LLM (`gpt-4.1-mini`) is instructed to answer _only_ from the provided context:

```
You are a document analysis assistant.
Answer the user's question using only the context below.
If the answer is not in the context, say: "I don't know based on the provided document."

Context:
<retrieved chunks>

Question:
<user question>
```

This grounding prevents hallucination — the model is explicitly told to stay within the retrieved evidence.

---

## Getting Started

### Prerequisites

- Node.js 18 or later (ESModules support required)
- An [OpenAI API key](https://platform.openai.com/api-keys)

### Installation

```bash
cd node-rag-demo
npm install
```

### Configuration

Create a `.env` file in `node-rag-demo/`:

```env
OPENAI_API_KEY=sk-...
```

### Run

```bash
npm test
# or: node index.js
```

**Expected output:**

```
Building vector store...
Retrieving relevant chunks...
Answering question...

Answer:
Aionic focuses on composable architecture, Contentful implementations,
AI enablement, and custom product engineering...
```

---

## Try It Yourself

Swap out `document.txt` with any plain text document (a product spec, a blog post, a legal agreement) and change the `question` variable in `index.js` to ask something relevant. The pipeline requires no code changes.

---

## What's Next in the Series

| Part                | Topic                                                                   |
| ------------------- | ----------------------------------------------------------------------- |
| **Part 1** _(this)_ | From scratch — chunking, embeddings, cosine similarity, in-memory store |
| Part 2              | Persistent vector store with a real database                            |
| Part 3              | Multi-document RAG & metadata filtering                                 |
| Part 4              | Streaming answers and a simple chat UI                                  |

---

## Dependencies

| Package  | Purpose                                                                     |
| -------- | --------------------------------------------------------------------------- |
| `openai` | Embeddings (`text-embedding-3-small`) and chat completions (`gpt-4.1-mini`) |
| `dotenv` | Load `OPENAI_API_KEY` from `.env`                                           |

No vector database. No orchestration framework. Just the fundamentals.
