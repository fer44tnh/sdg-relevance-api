"""HTTP layer around classify(). Run locally with:

    uvicorn sdg_api.api:app --reload

Then open http://127.0.0.1:8000/docs
"""

from typing import Literal

from fastapi import FastAPI, HTTPException
from openai import OpenAIError
from pydantic import BaseModel, Field

from . import judge
from .config import MODEL, PROMPT_FILE, VALID_SDGS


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


app = FastAPI(title='SDG relevance API',
              description=f'Judge prompt {PROMPT_FILE} on {MODEL} (default settings).')


@app.get('/health')
def health():
    return {'status': 'ok', 'model': MODEL, 'prompt': PROMPT_FILE, 'valid_sdgs': VALID_SDGS}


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
