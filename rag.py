from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# -------------------------------
# 1. Knowledge Base (Documents)
# -------------------------------
documents = [
    "Artificial Intelligence enables machines to think.",
    "Machine Learning is a subset of Artificial Intelligence.",
    "Deep Learning uses neural networks with many layers.",
    "RAG improves LLM accuracy by retrieving relevant context."
]

# -------------------------------
# 2. Embedding Model (RAG)
# -------------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

doc_embeddings = embed_model.encode(documents)

dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(doc_embeddings))

# -------------------------------
# 3. Local Language Model (LLM)
# -------------------------------
generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

# -------------------------------
# 4. RAG + LLM Function
# -------------------------------
def get_rag_answer(question: str):

    # 1️⃣ Convert question → vector
    query_embedding = embed_model.encode([question])

    # 2️⃣ Retrieve relevant documents
    D, I = index.search(np.array(query_embedding), k=2)

    # 3️⃣ Build context from retrieved docs
    context = ""
    for idx in I[0]:
        context += documents[idx] + " "

    # 4️⃣ Create prompt (RAG → LLM connection)
    prompt = (
        f"Context: {context}\n"
        f"Question: {question}\n"
        f"Answer:"
    )

    # 5️⃣ Generate answer using local LLM
    result = generator(
        prompt,
        max_length=120,
        num_return_sequences=1
    )

    return result[0]["generated_text"]
