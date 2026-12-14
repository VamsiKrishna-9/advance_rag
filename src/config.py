
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.embeddings import Embeddings
from fastembed import TextEmbedding


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
import hashlib

groq_key = os.getenv("GROQ_API_KEY", "")

print("GROQ KEY CHECK:")
print("Loaded:", bool(groq_key))
print("Length:", len(groq_key))
print("Prefix valid:", groq_key.startswith("gsk_"))
print(
    "Fingerprint:",
    hashlib.sha256(groq_key.encode()).hexdigest()[:12]
)


class FastEmbedEmbeddings(Embeddings):
    def __init__(self):
        self.model_name = "sentence-transformers/all-MiniLM-L6-v2"
        self.model = TextEmbedding(
            model_name=self.model_name,
            threads=2
        )

    def embed_documents(self, texts):
        return [
            vector.tolist()
            for vector in self.model.embed(texts)
        ]

    def embed_query(self, text):
        return next(
            self.model.query_embed(text)
        ).tolist()


embeddings = FastEmbedEmbeddings()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=groq_key
)
