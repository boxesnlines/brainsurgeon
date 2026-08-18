import torch
from transformer_lens import HookedTransformer

MODEL_NAME = "gpt2"
DEVICE = "cuda"

# HookedTransformer gives hook access to intermediate residual streams
# (needed for logit lens) while still being the same GPT-2 weights raw
# `transformers` would load — not a different/approximate model.
# `from_pretrained` is deprecated in transformer_lens 3.x in favor of
# `TransformerBridge`, but that API isn't stable/documented enough yet to
# adopt for this; the deprecation warning is expected and safe to ignore.
# It also warns that `from_pretrained_no_processing` is preferred for
# reduced precision — that variant skips the LayerNorm-folding processing
# this project actually wants for logit lens (folded LN is the standard
# convenience for reading the residual stream), and get_top_k_candidates'
# output was verified this session to match raw-`transformers` closely
# (same top-5 set/ranking, probabilities within ~1-3% relative) despite
# the warning, so the default processed load is used as-is.
model = HookedTransformer.from_pretrained(MODEL_NAME, dtype=torch.float16, device=DEVICE)
tokenizer = model.tokenizer
model.eval()

N_LAYERS = model.cfg.n_layers


def _top_k_from_logits(logits: torch.Tensor, top_k: int):
    probs = torch.softmax(logits.float(), dim=-1)
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    top_probs, top_ids = probs.topk(top_k)

    return [
        {
            "token_id": token_id,
            "token": tokenizer.decode([token_id]),
            "prob": top_probs[i].item(),
            "logprob": logprobs[token_id].item(),
        }
        for i, token_id in enumerate(top_ids.tolist())
    ]


@torch.inference_mode()
def get_top_k_candidates(prefix_token_ids: list[int], top_k: int):
    input_ids = torch.tensor([prefix_token_ids], device=DEVICE)
    logits = model(input_ids)[0, -1]
    return _top_k_from_logits(logits, top_k)


@torch.inference_mode()
def get_logit_lens_predictions(prefix_token_ids: list[int], top_k: int):
    """For each layer, apply the model's own final layer norm + unembedding
    to that layer's residual stream (at the last position) — the standard
    logit lens technique: "what would the model have predicted if it
    stopped here?" This is an approximation, not the model's literal
    per-layer computation — the final layer norm was only ever trained for
    the true final layer.
    """
    input_ids = torch.tensor([prefix_token_ids], device=DEVICE)
    _, cache = model.run_with_cache(
        input_ids,
        names_filter=lambda name: name.endswith("hook_resid_post"),
    )

    layers = []
    for layer in range(N_LAYERS):
        resid = cache["resid_post", layer][0, -1]
        logits = model.unembed(model.ln_final(resid))
        layers.append({"layer": layer, "candidates": _top_k_from_logits(logits, top_k)})

    return layers
