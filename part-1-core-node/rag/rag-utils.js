import openai from "../openai-client.js";
/**
 *
 * Chunking
 *
 * Large documents are split into smaller pieces.
 * This matters because you usually do not want to send the whole document to the model every time.
 *
 */

export function chunkText(text, chunkSize = 500, overlap = 100) {
  const chunks = [];
  let start = 0;

  while (start < text.length) {
    const end = start + chunkSize;
    chunks.push(text.slice(start, end));
    start += chunkSize - overlap;
  }

  return chunks;
}

/**
 * Embedding Creation
 * Embeddings are vector representations of text that capture semantic meaning.
 * We create embeddings for each chunk of text and for the user's question.
 * This allows us to compare the question to the chunks and find the most relevant ones.
 * Each chunk becomes a vector. Similar meanings should produce vectors that are close together.
 */
export async function createEmbedding(text) {
  const response = await openai.embeddings.create({
    model: "text-embedding-3-small",
    input: text,
  });

  return response.data[0].embedding;
}

export function cosineSimilarity(a, b) {
  const dotProduct = a.reduce((sum, value, i) => sum + value * b[i], 0);

  const magnitudeA = Math.sqrt(
    a.reduce((sum, value) => sum + value * value, 0),
  );
  const magnitudeB = Math.sqrt(
    b.reduce((sum, value) => sum + value * value, 0),
  );

  return dotProduct / (magnitudeA * magnitudeB);
}

export async function buildVectorStore(documentText) {
  const chunks = chunkText(documentText);

  const vectorStore = [];

  for (const chunk of chunks) {
    const embedding = await createEmbedding(chunk);

    vectorStore.push({
      text: chunk,
      embedding,
    });
  }

  return vectorStore;
}

export async function retrieveRelevantChunks(question, vectorStore, topK = 3) {
  const questionEmbedding = await createEmbedding(question);

  return vectorStore
    .map((item) => ({
      text: item.text,
      score: cosineSimilarity(questionEmbedding, item.embedding),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
}
