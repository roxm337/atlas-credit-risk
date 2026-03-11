import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from schemas import CreditRiskRequest, CreditRiskResponse, HealthResponse
from predictor import get_predictor, CreditRiskPredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("credit_risk")
START_TIME = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_predictor()
    logger.info("Service Started - Model Ready")
    yield


app = FastAPI(
    title="Service de Risque de Crédit - Maroc",
    description="Scoring de risque de crédit pour le marché marocain",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    latency_ms = (time.time() - start) * 1000
    logger.info(f"{request.method} {request.url.path} -> {response.status_code} ({latency_ms:.1f}ms)")
    return response


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health(predictor: CreditRiskPredictor = Depends(get_predictor)):
    return HealthResponse(
        status="ok",
        model_loaded=predictor.model is not None,
        model_version=predictor.version,
        uptime_seconds=round(time.time() - START_TIME, 1),
    )


@app.post("/predict", response_model=CreditRiskResponse, tags=["Prediction"])
def predict(request: CreditRiskRequest, predictor: CreditRiskPredictor = Depends(get_predictor)):
    try:
        t_start = time.time()
        result = predictor.predict(request.model_dump())
        latency_ms = (time.time() - t_start) * 1000
        return CreditRiskResponse(user_id=request.user_id, latency_ms=round(latency_ms, 2), **result)
    except Exception as e:
        logger.error(f"Predict error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


@app.post("/predict/batch", response_model=list[CreditRiskResponse], tags=["Prediction"])
def predict_batch(requests: list[CreditRiskRequest], predictor: CreditRiskPredictor = Depends(get_predictor)):
    if len(requests) > 100:
        raise HTTPException(status_code=400, detail="Max batch size is 100")
    
    results = []
    for req in requests:
        res = predictor.predict(req.model_dump())
        results.append(CreditRiskResponse(user_id=req.user_id, **res))
    return results


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})
