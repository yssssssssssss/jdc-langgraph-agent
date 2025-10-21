from pydantic import BaseModel
from typing import List, Literal

class Task(BaseModel):
    id: str
    status: Literal["pending", "processing", "complete", "failed"]
    log: List[str] = []