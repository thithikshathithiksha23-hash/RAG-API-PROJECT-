from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from rag import get_rag_answer

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/ask")
def ask(question: str):
    return {"answer": get_rag_answer(question)}
