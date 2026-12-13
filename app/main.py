"""FastAPI application entrypoint with static UI, health check, and database lifecycle."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.routes import router as api_router
from app.config import Settings, get_settings
from app.database import get_db, init_db
from app.schemas import HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database schema and pgvector extension on application startup."""
    try:
        init_db()
    except Exception as exc:  # noqa: BLE001
        logger.error("Database initialization failed during startup: %s", exc)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Production-ready Multi-Document Agentic RAG Knowledge Assistant with "
            "PostgreSQL pgvector Hybrid Search (RRF), LLM Re-ranking, Groundedness Verification, "
            "and inline page-level citations."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check(
        db: Session = Depends(get_db),
        cfg: Settings = Depends(get_settings),
    ) -> HealthResponse:
        db_status = "connected"
        try:
            db.execute(text("SELECT 1"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Health check DB ping failed: %s", exc)
            db_status = "disconnected"

        try:
            provider = cfg.resolve_provider()
        except RuntimeError:
            provider = "misconfigured"

        return HealthResponse(
            status="ok" if db_status == "connected" else "degraded",
            database=db_status,
            llm_provider=provider,
            version=cfg.app_version,
        )

    return app


app = create_app()
