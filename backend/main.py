from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model import (
    boost_token,
    get_logit_lens_predictions,
    get_top_k_candidates,
    get_vocab,
    reset_model,
    tokenizer,
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExpandRequest(BaseModel):
    prefix_token_ids: list[int]
    top_k: int = 5


class Candidate(BaseModel):
    token_id: int
    token: str
    prob: float
    logprob: float


class ExpandResponse(BaseModel):
    candidates: list[Candidate]


class TokenizeRequest(BaseModel):
    prompt: str


class TokenizeResponse(BaseModel):
    token_ids: list[int]
    tokens: list[str]


class LogitLensRequest(BaseModel):
    prefix_token_ids: list[int]
    top_k: int = 3


class LogitLensLayer(BaseModel):
    layer: int
    candidates: list[Candidate]


class LogitLensResponse(BaseModel):
    layers: list[LogitLensLayer]


class BoostRequest(BaseModel):
    prefix_token_ids: list[int]
    target_token_id: int
    # Probability the target should reach at exactly this branch point.
    target_prob: float = Field(default=0.8, gt=0.0, lt=1.0)


class BoostResponse(BaseModel):
    prob_before: float
    prob_after: float


class VocabEntry(BaseModel):
    token_id: int
    token: str


class VocabResponse(BaseModel):
    tokens: list[VocabEntry]


@app.post("/expand", response_model=ExpandResponse)
def expand(request: ExpandRequest) -> ExpandResponse:
    candidates = get_top_k_candidates(request.prefix_token_ids, request.top_k)
    return ExpandResponse(candidates=candidates)


@app.post("/logit_lens", response_model=LogitLensResponse)
def logit_lens(request: LogitLensRequest) -> LogitLensResponse:
    layers = get_logit_lens_predictions(request.prefix_token_ids, request.top_k)
    return LogitLensResponse(layers=layers)


@app.post("/tokenize", response_model=TokenizeResponse)
def tokenize(request: TokenizeRequest) -> TokenizeResponse:
    token_ids = tokenizer.encode(request.prompt, add_special_tokens=False)
    tokens = [tokenizer.decode([token_id]) for token_id in token_ids]
    return TokenizeResponse(token_ids=token_ids, tokens=tokens)


@app.post("/surgery/boost", response_model=BoostResponse)
def surgery_boost(request: BoostRequest) -> BoostResponse:
    try:
        result = boost_token(
            request.prefix_token_ids, request.target_token_id, request.target_prob
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    return BoostResponse(**result)


@app.post("/surgery/reset")
def surgery_reset() -> dict:
    reset_model()
    return {"success": True}


@app.get("/vocab", response_model=VocabResponse)
def vocab() -> VocabResponse:
    return VocabResponse(tokens=get_vocab())
