"""FastAPI entry point for Caption Bali."""
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from .helpers import load_predictor
from .models import CaptionResponse, HealthResponse
from .validations import read_image


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predict, app.state.metadata = load_predictor()
    yield


app = FastAPI(
    title="Image Captioning API",
    version="2.0.0",
    lifespan=lifespan,
    description="Caption gambar budaya Bali menggunakan checkpoint model proyek.",
)


@app.get("/health")
def health(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", **request.app.state.metadata)


@app.post("/caption")
async def create_caption(
    request: Request, image: Annotated[UploadFile, File()]
) -> CaptionResponse:
    input_image = await read_image(image)
    caption = await run_in_threadpool(request.app.state.predict, input_image)
    metadata = request.app.state.metadata
    return CaptionResponse(
        filename=image.filename,
        caption=caption,
        model=metadata["model_id"],
        device=metadata["device"],
    )
