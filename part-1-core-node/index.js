import fs from "fs";
import openai from "./openai-client.js";
import { buildVectorStore, retrieveRelevantChunks } from "./rag/rag-utils.js";

async function answerQuestion(question, relevantChunks) {
  const context = relevantChunks.map((chunk) => chunk.text).join("\n\n---\n\n");

  const response = await openai.responses.create({
    model: "gpt-4.1-mini",
    input: `
You are a document analysis assistant.

Answer the user's question using only the context below.
If the answer is not in the context, say: "I don't know based on the provided document."

Context:
${context}

Question:
${question}
`,
  });

  return response.output_text;
}

async function main() {
  const documentText = fs.readFileSync("document.txt", "utf8");

  console.log("Building vector store...");
  const vectorStore = await buildVectorStore(documentText);

  const question = "What does Aionic focus on?";

  console.log("Retrieving relevant chunks...");
  const relevantChunks = await retrieveRelevantChunks(question, vectorStore);

  console.log("Answering question...");
  const answer = await answerQuestion(question, relevantChunks);

  console.log("\nAnswer:");
  console.log(answer);
}

main().catch(console.error);
