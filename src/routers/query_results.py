from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.dto.query_dto import QueryDTO
from src.answer_generation.Generation import Generator

query_router = FastAPI()
query_router.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

@query_router.get("/get_query")
def fetch_query():
    return "this is the query"

@query_router.post("/fetch_query")
def fetch_query(query_dto: QueryDTO):
    """
    to fetch rag results
    :param query_dto:
    :return: str
    """
    generator = Generator()
    return generator.get_answer(query_dto.query)


