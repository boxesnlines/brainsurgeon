from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model import get_logit_lens_predictions, get_top_k_candidates, tokenizer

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
    token_ids = tokenizer.encode(request.prompt)
    tokens = [tokenizer.decode([token_id]) for token_id in token_ids]
    return TokenizeResponse(token_ids=token_ids, tokens=tokens)
