from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class Movie(BaseModel):
    movie_id: int
    title: str
    genres: List[str]
    score: Optional[float] = None


class Recommendations(BaseModel):
    model: str
    user_id: Optional[int] = None
    items: List[Movie]


class HistoryRequest(BaseModel):
    movie_ids: List[int] = Field(..., min_length=1)
    model: str = "HSTU"
    k: int = Field(10, ge=1, le=100)


class ColdStartRequest(BaseModel):
    genres: List[str] = Field(..., min_length=1)
    k: int = Field(10, ge=1, le=100)


class Feedback(BaseModel):
    user_id: int
    movie_id: int
    model: str
    event: Literal["click", "watch", "skip"]
