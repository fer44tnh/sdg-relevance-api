"""HTTP layer around classify() (Part 1, OpenAI judge) and the SDG classifier (Part 2). Run locally with:

    uvicorn sdg_api.api:app --reload

Then open http://127.0.0.1:8000/ (the demo page) or http://127.0.0.1:8000/docs
"""

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from openai import OpenAIError
from pydantic import BaseModel, Field

from . import config, judge
from .config import MODEL, PROMPT_FILE, VALID_SDGS
from .predictor import ModelUnavailable, load_predictor, load_predictor_from_registry, truncate

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / 'static'


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, description='The excerpt to judge')
    sdg: int = Field(..., ge=VALID_SDGS[0], le=VALID_SDGS[-1], description='SDG number under evaluation')


class Usage(BaseModel):
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int


class ClassifyResponse(BaseModel):
    sdg: int
    sdg_name: str
    label: Literal[0, 1]
    decision: Literal['relevant', 'not relevant']
    raw_response: str
    model: str
    prompt: str
    n_api_calls: int
    usage: Usage
    cost_usd: float


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description=f'The text to classify. Texts longer than '
                                                     f'{config.MAX_PREDICT_CHARS:,} characters are truncated.')


class SDGScore(BaseModel):
    sdg: int
    name: str
    probability: float


class PredictResponse(BaseModel):
    top3: list[SDGScore] = Field(..., description='The 3 most probable SDGs, highest first')
    model: str
    model_version: str = Field(..., description='sha256 prefix of the model file, or the MLflow '
                               'registry version (e.g. sdg-classifier/v3)')
    latency_ms: float = Field(..., description='Server-side time to truncate and predict (network not included)')
    warning: Optional[str] = Field(None, description='Set when the text was truncated')


def load_classifier(app):
    """Load the /predict model once. On failure, keep the reason; /predict then answers 503."""
    try:
        if config.CLASSIFIER_MODEL_URI:
            predictor = load_predictor_from_registry(config.CLASSIFIER_MODEL_URI)
        else:
            predictor = load_predictor(config.CLASSIFIER_MODEL_PATH)
        app.state.predictor, app.state.predictor_error = predictor, None
    except ModelUnavailable as exc:
        app.state.predictor, app.state.predictor_error = None, str(exc)
        log.warning('/predict disabled: %s', exc)


@asynccontextmanager
async def lifespan(app):
    load_classifier(app)
    yield


app = FastAPI(title='SDG relevance API', lifespan=lifespan,
              description=f'/classify: judge prompt {PROMPT_FILE} on {MODEL} (default settings). '
                          '/predict: local TF-IDF + logistic-regression classifier over SDGs 1-15 (no API cost).')
app.state.predictor, app.state.predictor_error = None, 'the model has not been loaded (server startup did not run)'


@app.get('/', include_in_schema=False)
def demo_page():
    return FileResponse(STATIC_DIR / 'index.html')


@app.get('/health')
def health():
    p = app.state.predictor
    return {'status': 'ok', 'model': MODEL, 'prompt': PROMPT_FILE, 'valid_sdgs': VALID_SDGS,
            'classifier': {'loaded': p is not None, 'model': p.name if p else None,
                           'model_version': p.version if p else None, 'error': app.state.predictor_error}}


@app.post('/classify', response_model=ClassifyResponse)
def classify_endpoint(req: ClassifyRequest):
    if not req.text.strip():
        raise HTTPException(status_code=422, detail='text must not be blank')
    try:
        return judge.classify(req.text, req.sdg)
    except judge.NoValidLabelError as exc:
        raise HTTPException(status_code=502, detail={
            'error': str(exc), 'raw_response': exc.raw_response, 'n_api_calls': exc.n_api_calls,
            'usage': exc.usage, 'cost_usd': exc.cost_usd})
    except OpenAIError as exc:
        raise HTTPException(status_code=502, detail={'error': f'OpenAI error: {type(exc).__name__}: {exc}'})


@app.post('/predict', response_model=PredictResponse,
          responses={503: {'description': 'The classifier model is not available; /classify still works'}})
def predict_endpoint(req: PredictRequest):
    if not req.text.strip():
        raise HTTPException(status_code=422, detail='text must not be blank')
    p = app.state.predictor
    if p is None:
        raise HTTPException(status_code=503, detail={
            'error': 'The SDG classifier is not available, so /predict cannot answer. /classify is not affected.',
            'reason': app.state.predictor_error})
    t0 = time.perf_counter()
    text, warning = truncate(req.text, config.MAX_PREDICT_CHARS)
    top3 = p.top3(text)
    latency_ms = (time.perf_counter() - t0) * 1000
    return {'top3': top3, 'model': p.name, 'model_version': p.version,
            'latency_ms': round(latency_ms, 2), 'warning': warning}
