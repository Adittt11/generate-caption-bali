"""API errors with standard FastAPI JSON responses."""
from fastapi import HTTPException


class ApiException(HTTPException):
    def __init__(self, status_code: int, message: str):
        super().__init__(status_code=status_code, detail=message)
