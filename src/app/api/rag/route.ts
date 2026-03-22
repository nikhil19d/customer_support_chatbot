
export const runtime = "nodejs";

import { PuppeteerWebBaseLoader } from "@langchain/community/document_loaders/web/puppeteer";
import * as puppeteer from "puppeteer";
import * as cheerio from "cheerio";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { Document } from "langchain";
import { CohereEmbeddings } from "@langchain/cohere";

import pc from "../../../../utils/pinecone";
import { v4 as uuidv4 } from "uuid";

/**
 * Clean scraped HTML content
 */
const dataCleanUp = (pageContent: string) => {
  const $ = cheerio.load(pageContent);
  $("script, style").remove();
  const cleanedData = $.text();
  return cleanedData.replace(/[\x00-\x1F\x7F-\x9F]/g, "").trim();
};

export async function POST(request: Request) {
  try {
    const { url } = await request.json();

    if (!url) {
      return Response.json(
        { message: "URL is required" },
        { status: 400 }
      );
    }

    /**
     * 1️⃣ Web Scraping
     */
    const loader = new PuppeteerWebBaseLoader(url, {
      launchOptions: {
        headless: true,
        args: [
          "--no-sandbox",
          "--disable-setuid-sandbox",
          "--disable-dev-shm-usage",
          "--disable-gpu",
        ],
      },
      async evaluate(page: puppeteer.Page, browser: puppeteer.Browser) {
        try {
          await page.goto(url, { waitUntil: "domcontentloaded", timeout: 60000 });

          const textContent = await page.evaluate(() => {
            const bodyElement = document.querySelector("body");
            return bodyElement ? bodyElement.textContent : "";
          });

          await browser.close();
          return textContent || "";
        } catch (error) {
          console.error("Scraping error:", error);
          await browser.close();
          return "";
        }
      },
    });

    const docs = await loader.load();

    if (!docs || docs.length === 0) {
      return Response.json(
        { message: "No content scraped" },
        { status: 400 }
      );
    }

    /**
     * 2️⃣ Clean Data
     */
    const pageContent = docs[0].pageContent;
    const cleanContent = dataCleanUp(pageContent);

    /**
     * 3️⃣ Split Text
     */
    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: 1000,
      chunkOverlap: 100,
    });

    const splitDocs = await splitter.splitDocuments([
      new Document({ pageContent: cleanContent }),
    ]);

    /**
     * 4️⃣ Initialize Cohere Embeddings
     */
    const embeddings = new CohereEmbeddings({
      apiKey: process.env.COHERE!,
      model: "embed-english-v3.0",
    });

    /**
     * 5️⃣ Batch Embed (FASTER)
     */
    const texts = splitDocs.map((doc) => doc.pageContent);

    const vectors = await embeddings.embedDocuments(texts);

    /**
     * 6️⃣ Upsert into Pinecone
     */
    const index = pc.Index("ai-customer-support");

    const upsertData = vectors.map((vector, i) => ({
      id: uuidv4(),
      values: vector,
      metadata: {
        text: texts[i],
        source: url,
      },
    }));

    await index.upsert(upsertData);

    return Response.json({
      success: true,
      message: "Website scraped and indexed successfully",
      chunksStored: upsertData.length,
    });

  } catch (error: any) {
    console.error("Error in RAG ingestion:", error);

    return Response.json(
      {
        success: false,
        message: "Failed to scrape and index website",
        error: error.message,
      },
      { status: 500 }
    );
  }
}
