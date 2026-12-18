import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api import analysis, auth, chat, datasets, ml, system
from .config import get_settings
from .db import init_db
from .services import job_handlers  # noqa: F401  (register background job handlers)
from .services.sandbox import SandboxError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")
settings = get_settings()

app = FastAPI(title=settings.app_name, version="1.0.0",
              description="Autonomous data analysis, statistics, AutoML, forecasting, XAI and reporting.")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

for r in (auth.router, datasets.router, analysis.router, ml.router, chat.router, system.router):
    app.include_router(r)


@app.on_event("startup")
def _startup():
    init_db()
    from .services.sandbox import prewarm
    prewarm()
    if settings.secret_key.startswith("change-me"):
        log.warning("SECRET_KEY is the default value — set SECRET_KEY in backend/.env for any shared deployment")


@app.exception_handler(ValueError)
async def _value_error(_: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(SandboxError)
async def _sandbox_error(_: Request, exc: SandboxError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(KeyError)
async def _key_error(_: Request, exc: KeyError):
    return JSONResponse(status_code=400, content={"detail": f"Missing or unknown field/column: {exc}"})


@app.exception_handler(Exception)
async def _unhandled(_: Request, exc: Exception):
    log.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"detail": f"Internal error: {type(exc).__name__}: {exc}"[:500]})


@app.get("/api/health")
def health():
    return {"status": "ok", "app": settings.app_name}
