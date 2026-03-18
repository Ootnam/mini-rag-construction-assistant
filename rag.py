from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np
import faiss
import requests

class MiniRAG:
    def __init__(self, chunks):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        embeddings = self.model.encode(texts)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(np.array(embeddings))

    def retrieve(self, query, k=5):
        query_vec = self.model.encode([query])
        distances, indices = self.index.search(query_vec, k)

        candidates = [self.chunks[i] for i in indices[0]]

        # Reranking
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.reranker.predict(pairs)

        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

        return ranked[:3]   # return full info (text + source)

    def build_prompt(self, context, query):
        return f"""
You are a strict AI assistant.

STRICT RULES:
1. Answer ONLY using the provided context.
2. Do NOT use any external knowledge.
3. If the answer is not present in the context, reply EXACTLY:
   "Not found in documents"
4. Extract ALL relevant points.
5. Answer in clear bullet points.

Context:
{context}

Question:
{query}

Answer:
"""

    def generate_answer(self, prompt):
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": "Bearer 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",
                "Content-Type": "application/json"
            },
            json={
                "model": "openai/gpt-3.5-turbo",
                "messages": [{"role": "user", "content": prompt}]
            }
        )

        data = response.json()

        if "choices" in data:
            return data["choices"][0]["message"]["content"]
        else:
            return f"Error: {data}"

    def query(self, user_query):
        retrieved = self.retrieve(user_query)

        context = "\n\n".join([r[0]["text"] for r in retrieved])

        prompt = self.build_prompt(context, user_query)
        answer = self.generate_answer(prompt)

        return retrieved, answer