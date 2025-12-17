import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { OpenAIEmbeddings } from "@langchain/openai";
import { PineconeStore } from "@langchain/pinecone";
import { Pinecone as PineconeClient } from "@pinecone-database/pinecone";
import dotenv from "dotenv";
import { load } from "@langchain/community/load";
dotenv.config();


const embeddings = new OpenAIEmbeddings({
  model: "text-embedding-3-small",
  apiKey: process.env.OPENAI_API_KEY,
});

const pinecone = new PineconeClient({
  apiKey: process.env.PINECONE_API_KEY,
});
const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEXNAME);


export const vectorStore = await  PineconeStore.fromExistingIndex(embeddings, {
  pineconeIndex,
  maxConcurrency: 5,
});    

export async function indexdocuments(filepath) {

    // did pdf loader

    const loader = new PDFLoader(filepath ,{splitPages: false});
    const doc = await loader.load();

    // did content splitter to create chunks

    const splitter = new RecursiveCharacterTextSplitter(
    { chunkSize: 500,
      chunkOverlap: 100 })
    const texts = await splitter.splitText(doc[0].pageContent);

    // to create documents with metadata for each chunk to be stored in vector db 

    const documents = texts.map((chunk) => {
        return {
            pageContent: chunk,
            metadata: doc[0].metadata    
        }
     });   

    // add documents to vector store

     await vectorStore.addDocuments(documents);
    // console.log( documents);
}