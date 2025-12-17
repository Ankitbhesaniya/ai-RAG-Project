import readline from "node:readline/promises";
import Groq from "groq-sdk";
import dotenv from "dotenv";
import { vectorStore } from "./prepare.js";
dotenv.config();

// setup llm 
const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

export async function chat() {
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });
  
  // chat loop
  while(true)   {
    const userInput = await rl.question("You: ");
    if(userInput.toLowerCase() === "exit") {
      console.log("Exiting chat...");
      break;
    }  
    // retrival
    
        const relevantchunks =  await vectorStore.similaritySearch(userInput, 3)
        const context = relevantchunks.map((chunk) => chunk.pageContent).join("\n---\n");
    // chat completion


    const STSTEM_PROMT = `You are an AI assistant helping employees of a company by answering questions based on the provided context from internal documents.
     Use the context to provide accurate and relevant answers.
      If the context does not contain the answer, respond with "I don't know".`

    // generate response

    const chatCompletion = await groq.chat.completions.create({
        messages: [
        { 
            role: "system",
            content: STSTEM_PROMT,
        },
        {
            role: "user",
            content: `Context: ${context}\n\nQuestion: ${userInput}`,   
        },
        ],
        model: "openai/gpt-oss-20b",  

    });
    console.log("AI: ", chatCompletion.choices[0].message.content);
  }
    rl.close();
}

chat();


//   const chatCompletion = await groq.chat.completions.create({
//         messages: [
//         {
//             role: "user",
//             content: "Explain the importance of fast language models",
//         },
//         ],
//         model: "openai/gpt-oss-20b",
//     });