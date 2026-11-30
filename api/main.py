"""FastAPI application entrypoint for neuro.gen local/production API server."""

from __future__ import annotations

import logging

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import router
from config.settings import configure_logging, get_settings
from database.db import get_db

logger = logging.getLogger("neurogen.api")


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    get_db()  # Ensure schema & seed exist before serving requests

    application = FastAPI(
        title="neuro.gen API",
        description="Neuro-Symbolic Intelligence Platform REST API",
        version=settings.version,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error while processing request."},
        )

    application.include_router(router)
    return application


app = create_app()


if __name__ == "__main__":
    cfg = get_settings()
    uvicorn.run("api.main:app", host=cfg.api_host, port=cfg.api_port, reload=False)
