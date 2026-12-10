"""One Python entrypoint for business and RAG; no unguarded internal HTTP API."""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import SQLAlchemyError
from app.core.config import SERVICE_ROOT
from app.business.database import initialize
from app.business.lifecycle import BusinessError
from app.business.routes import router
from app.services.providers import ProviderError


@asynccontextmanager
async def lifespan(app):
    initialize()
    yield


app = FastAPI(title="文据 · Python RAG", version="2.0.0", lifespan=lifespan)
app.include_router(router)
from app.business.product_service import router as product_router,integration_router
app.include_router(product_router)
app.include_router(integration_router)
from app.business.collaboration import router as collaboration_router
app.include_router(collaboration_router)
from app.business.web_sources import router as sources_router
app.include_router(sources_router)
from app.business.insurance import router as insurance_router
app.include_router(insurance_router)
from app.business.insurance_chat import router as insurance_chat_router
app.include_router(insurance_chat_router)
from app.business.insurance_pdf import router as insurance_pdf_router
app.include_router(insurance_pdf_router)
from app.business.observability import router as observability_router
app.include_router(observability_router)


@app.exception_handler(BusinessError)
async def business_error(request: Request, error: BusinessError):
    return JSONResponse(
        status_code=error.status, content={"code": error.code, "message": error.message}
    )


@app.exception_handler(ProviderError)
async def model_error(request: Request, error: ProviderError):
    return JSONResponse(
        status_code=503, content={"code": "MODEL_UNAVAILABLE", "message": str(error)}
    )


@app.exception_handler(ValueError)
async def value_error(request: Request, error: ValueError):
    return JSONResponse(
        status_code=422, content={"code": "INVALID_INPUT", "message": str(error)}
    )


@app.exception_handler(SQLAlchemyError)
async def database_error(request: Request, error: SQLAlchemyError):
    return JSONResponse(
        status_code=503,
        content={
            "code": "DATABASE_UNAVAILABLE",
            "message": "Database operation failed; inspect local health. No credentials logged.",
        },
    )


@app.get("/health")
def health():
    return {"status": "ok", "backend": "python"}


@app.get("/actuator/health")
def compatibility_health():
    return {"status": "UP", "backend": "python"}


app.mount(
    "/", StaticFiles(directory=SERVICE_ROOT / "static", html=True), name="frontend"
)
