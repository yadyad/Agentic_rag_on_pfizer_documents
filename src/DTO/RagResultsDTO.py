from dataclasses import dataclass
from typing import List, Any, Sequence, Dict

from src.Retreival.hybrid_retriever import RetrievedChunk


class RagResultsTextDTO:
    raw_text:str
    document_name:str
    headings:List[str]
    page_numbers:List[int]

    def __init__(self, chunk :RetrievedChunk):
        self.raw_text = chunk.text
        self.document_name = chunk.payload["document_metadata"]["source_filename"]
        self.headings = chunk.payload["headings"]
        self.page_numbers = chunk.payload["page_numbers"]
