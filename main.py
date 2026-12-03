import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from threadpoolctl import threadpool_limits

from predictor import CreditRiskPredictor
from schemas import (
    CardDefaultRequest,
    CardDefaultResponse,
    CreditRiskRequest,
    CreditRiskResponse,
    HealthResponse,
)

logger = logging.getLogger("uvicorn.error")
MAX_BATCH_SIZE = 100


@asynccontextmanager
async def lifespan(app: FastAPI):
    with threadpool_limits(limits=1):
        predictor = CreditRiskPredictor()
        app.state.predictor = predictor
        app.state.started_at = time.monotonic()
        logger.info("Models ready (BNPL %s, card default %s)", predictor.version, predictor.card_version)
        try:
            yield
        finally:
            del app.state.predictor


app = FastAPI(
    title="Atlas Credit Risk",
    description="Morocco BNPL demo scoring and a credit-card default benchmark",
    version="3.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def get_predictor(request: Request) -> CreditRiskPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models are not ready")
    return predictor


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health(request: Request, predictor: CreditRiskPredictor = Depends(get_predictor)):
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_version=predictor.version,
        card_model_version=predictor.card_version,
        uptime_seconds=round(time.monotonic() - request.app.state.started_at, 1),
    )


@app.post("/predict", response_model=CreditRiskResponse, tags=["BNPL demo"])
def predict(request: CreditRiskRequest, predictor: CreditRiskPredictor = Depends(get_predictor)):
    start = time.perf_counter()
    result, = predictor.predict_batch([request.model_dump()])
    return CreditRiskResponse(**result, latency_ms=round((time.perf_counter() - start) * 1000, 2))


@app.post("/predict/batch", response_model=list[CreditRiskResponse], tags=["BNPL demo"])
def predict_batch(requests: list[CreditRiskRequest], predictor: CreditRiskPredictor = Depends(get_predictor)):
    if len(requests) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=400, detail=f"Max batch size is {MAX_BATCH_SIZE}")
    return predictor.predict_batch([request.model_dump() for request in requests])


@app.post("/predict/card-default", response_model=CardDefaultResponse, tags=["Card default benchmark"])
def predict_card(request: CardDefaultRequest, predictor: CreditRiskPredictor = Depends(get_predictor)):
    start = time.perf_counter()
    result = predictor.predict_card(request.model_dump())
    return CardDefaultResponse(**result, latency_ms=round((time.perf_counter() - start) * 1000, 2))


@app.exception_handler(RequestValidationError)
async def request_validation_error(request: Request, exc: RequestValidationError):
    details = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": details})
