export default function extractText(content: any): string {
  if (typeof content === "string") return content;

  if (Array.isArray(content)) {
    return content
      .map((block) => {
        if (typeof block === "string") return block;
        if ("text" in block) return block.text;
        return "";
      })
      .join("");
  }

  return "";
}