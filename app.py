from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from database.create_table import create_tables
from database.metrics import get_metrics
from routes.chat import router as chat_router
from routes.ingestion import router as ingestion_router

load_dotenv()


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialize PostgreSQL and pgvector before serving requests."""
    create_tables()
    yield


app = FastAPI(
    title="AI-Powered Investor Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(ingestion_router, prefix="/api", tags=["Ingestion"])
app.include_router(chat_router, prefix="/api", tags=["Chat"])

static_dir = Path("static")
templates_dir = Path("templates")
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

templates = Jinja2Templates(directory=str(templates_dir)) if templates_dir.exists() else None


@app.get("/")
def dashboard(request: Request):
    if templates is None or not (templates_dir / "dashboard.html").exists():
        return {"message": "Investor Intelligence API is running. See /docs for API documentation."}
    metrics = get_metrics()
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "metrics": metrics,
            "total_companies": len(metrics),
            "total_reports": len(metrics),
        },
    )


@app.get("/api/metrics")
def metrics():
    return get_metrics()


@app.get("/health")
def health():
    return {"status": "healthy"}
