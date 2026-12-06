"""JSON response schemas."""
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    backend: str
    model_id: str
    model_path: str
    device: str


class CaptionResponse(BaseModel):
    filename: str | None
    caption: str
    model: str
    device: str
