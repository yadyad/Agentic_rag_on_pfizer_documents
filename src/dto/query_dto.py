from pydantic import BaseModel

class QueryDTO(BaseModel):
    query: str
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query": "What is Suzann Burk's role at the FDA, and what is the maximum monthly page-processing rate ALFOI states it can commit to for the Plaintiff's FOIA request without diverting resources?"
                }
            ]
        }
    }