from pydantic import BaseModel


class QueryRequest(BaseModel):
    query: str
    employee_id: str
    session_id: str
