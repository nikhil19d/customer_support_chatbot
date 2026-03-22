export const runtime = "nodejs";

import pc from "../../../../utils/pinecone";
import { CohereEmbeddings } from "@langchain/cohere";
import chatModel from "../../../../utils/cohere";
import { HumanMessage, SystemMessage } from "@langchain/core/messages";
import extractText from "../../../../utils/extract";

// =======================
// Query Pinecone
// =======================
async function queryIndex(query: string) {
  try {
    if (!process.env.COHERE) {
      throw new Error("COHERE API key missing");
    }

    const embeddings = new CohereEmbeddings({
      apiKey: process.env.COHERE!,
      model: "embed-english-v3.0",
    });

    const queryEmbedding = await embeddings.embedQuery(query);

    const index = pc.Index("ai-customer-support");

    const queryResponse = await index.query({
      vector: queryEmbedding,
      topK: 5,
      includeMetadata: true,
    });

    return queryResponse;
  } catch (err) {
    console.error("Embedding Error:", err);
    throw err;
  }
}

// =======================
// API Route
// =======================
export async function POST(request: Request) {
  try {
    const { message, language } = await request.json();

    if (!message) {
      throw new Error("Message is required");
    }

    // 🔎 Query Pinecone
    const pineconeQuery = await queryIndex(message);

    let relevantInfo = "";

    if (pineconeQuery?.matches?.length > 0) {
      relevantInfo = pineconeQuery.matches
        .map((match) => match.metadata?.text || "")
        .join("\n");
    }

    // =======================
    // System Prompt (Dynamic Formatting)
    // =======================
    const systemPrompt = new SystemMessage(`
You are an intelligent and highly adaptive AI assistant.

Your MOST IMPORTANT rule:
Infer the structure, tone, and format from the user's message and respond accordingly.

Formatting Behavior:
- If the user asks for an email → return a properly formatted email.
- If the user asks for a letter → return proper letter format.
- If the user asks for bullet points → return bullet points.
- If the user asks for numbered steps → return numbered steps.
- If the user asks for code → return properly formatted code block.
- If the user asks for comparison → return a table or structured comparison.
- If the user asks for explanation → return clean readable paragraphs.
- If no format is specified → choose the clearest professional structure.

Strict Rules:
- NEVER flatten structured content into one paragraph.
- NEVER ignore requested formatting.
- Preserve spacing and readability.
- Use clear headings where appropriate.

Respond naturally in ${language || "English"}.
`);

    // =======================
    // Build Messages
    // =======================
    const messages = relevantInfo
      ? [
        systemPrompt,
        new HumanMessage(
          `Use the following context to answer the user.\n\nContext:\n${relevantInfo}\n\nUser Query:\n${message}`
        ),
      ]
      : [systemPrompt, new HumanMessage(message)];

    // =======================
    // Invoke Model
    // =======================
    const apiResponse = await chatModel.invoke(messages);

    const responseMessage =
      extractText(apiResponse.content) ||
      "I'm not sure how to respond.";

    return new Response(
      JSON.stringify({
        success: true,
        body: { message: responseMessage },
      }),
      { status: 200 }
    );
  } catch (error: any) {
    console.error("API ERROR:", error);

    return new Response(
      JSON.stringify({
        success: false,
        reason: "Error generating response",
        error: error.message,
      }),
      { status: 500 }
    );
  }
}
