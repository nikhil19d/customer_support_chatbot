import { ChatCohere } from "@langchain/cohere"

const chatModel = new ChatCohere({
  apiKey: process.env.COHERE!,
  model: "command-a-03-2025", // good free tier model
  temperature: 0.7,
});

export default chatModel
