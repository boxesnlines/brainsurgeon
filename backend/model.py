import copy

import torch
from transformer_lens import HookedTransformer

import context_bank

MODEL_NAME = "gpt2"
# Runs on an NVIDIA GPU when there is one, otherwise on the CPU. float16 is
# only worth using on a GPU; many CPU ops are slow or unsupported in it.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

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
model = HookedTransformer.from_pretrained(MODEL_NAME, dtype=DTYPE, device=DEVICE)
tokenizer = model.tokenizer
# TransformerLens sets add_bos_token=True on this tokenizer for its own
# to_tokens() convenience — but nothing here calls that, and leaving it set
# means a plain tokenizer.encode() silently prepends <|endoftext|> as a BOS
# token that was never part of the actual prompt (GPT-2 base has no chat
# template/special-token handling; the prompt is just raw text — see
# SPEC.md). Undo it so /tokenize's output matches raw text exactly.
tokenizer.add_bos_token = False
model.eval()

N_LAYERS = model.cfg.n_layers

# ln_final has no learnable parameters here — TransformerLens's default
# from_pretrained load folds LayerNorm's scale/bias into unembed, so
# unembed.W_U/b_U are the entire "final readout" and the only sensible
# Surgery-mode edit target (confirmed by inspecting
# dict(model.ln_final.named_parameters()) -> {}).
_PRISTINE_UNEMBED_STATE = copy.deepcopy(model.unembed.state_dict())


@torch.inference_mode()
def _final_states(token_ids: list[int]) -> torch.Tensor:
    """What unembed actually reads at every position: the final layer norm
    applied to the last layer's residual stream, float32, [seq, d_model]."""
    input_ids = torch.tensor([token_ids], device=DEVICE)
    _, cache = model.run_with_cache(
        input_ids,
        names_filter=lambda name: name == f"blocks.{N_LAYERS - 1}.hook_resid_post",
    )
    resid = cache["resid_post", N_LAYERS - 1][0].float()
    return model.ln_final(resid).float()


def _bank_covariance() -> torch.Tensor:
    states = torch.cat(
        [
            _final_states(tokenizer.encode(sentence, add_special_tokens=False))
            for sentence in context_bank.SENTENCES
        ]
    )
    return states.T @ states / states.shape[0]


# The residual stream never changes when only unembed is edited, so this is
# computed once. See boost_token for why it exists.
_BANK_COV = _bank_covariance()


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


# How much extra weight the contexts right around the edit (the earlier
# positions of the same sentence, and the position after the boosted token)
# get relative to the generic bank when deciding what to leave alone.
_LOCAL_WEIGHT = 5.0


def boost_token(
    prefix_token_ids: list[int],
    target_token_id: int,
    target_prob: float = 0.8,
    ridge: float = 1.0,
):
    """Precisely raise one token's probability at one branch point.

    A rank-one edit to a single column of unembed's weight matrix — the
    one token's "output embedding" — and nothing else (no other column, no
    bias, no earlier layer). It's a real, persistent weight change, applied
    in closed form (the ROME/MEMIT family), sized so the target reaches
    target_prob at this exact prefix. Edits accumulate across calls;
    reset_model() is the only way back to pristine weights.

    The naive version — gradient descent on this one example — is NOT
    precise, and this replaced it after measuring why: final-layer states
    at different positions are ~90% similar (they share a huge common
    component), so an update shaped like this position's state raises the
    token almost equally at every position. In testing, one such boost made
    " mat" the top prediction at 82 of 99 unrelated positions. Instead, the
    edit direction is this position's state *whitened* by the covariance of
    ordinary contexts (C^-1 k, with C estimated from context_bank plus the
    neighboring positions of this very sentence): directions that ordinary
    text already uses are suppressed, so the change lands on what's
    distinctive about this context. That cut the same measurement to 4 of
    99 — mostly near-identical contexts like "sat on the ___" elsewhere,
    which is legitimate generalization rather than damage.
    """
    if not prefix_token_ids:
        raise ValueError("prefix_token_ids must not be empty")

    # Everything the output layer sees for prefix + target: position
    # len(prefix)-1 is the branch point being edited; the rest (earlier
    # positions, and the one just after the target) are what to leave alone.
    states = _final_states([*prefix_token_ids, target_token_id])
    edit_idx = len(prefix_token_ids) - 1
    key = states[edit_idx]
    neighbors = torch.cat([states[:edit_idx], states[edit_idx + 1 :]])

    cov = _BANK_COV + _LOCAL_WEIGHT * (neighbors.T @ neighbors) / neighbors.shape[0]
    cov = cov + ridge * torch.eye(cov.shape[0], device=cov.device)
    direction = torch.linalg.solve(cov, key)

    with torch.no_grad():
        W_U = model.unembed.W_U
        b_U = model.unembed.b_U
        logits = key @ W_U.float() + b_U.float()
        prob_before = torch.softmax(logits, dim=-1)[target_token_id].item()

        # Gain needed on the target's logit for it to hold target_prob:
        #   p = e^(z_t+g) / (e^(z_t+g) + sum_{v!=t} e^(z_v))  =>  solve for g.
        others = logits.clone()
        others[target_token_id] = float("-inf")
        gain = (
            torch.log(torch.tensor(target_prob / (1.0 - target_prob), device=logits.device))
            + torch.logsumexp(others, dim=-1)
            - logits[target_token_id]
        ).clamp(min=0.0)

        if gain.item() > 0.0:
            scale = gain / (key @ direction)
            column = W_U[:, target_token_id].float() + scale * direction
            W_U[:, target_token_id] = column.to(W_U.dtype)

        logits = key @ W_U.float() + b_U.float()
        prob_after = torch.softmax(logits, dim=-1)[target_token_id].item()

    return {"prob_before": prob_before, "prob_after": prob_after}


def reset_model():
    model.unembed.load_state_dict(_PRISTINE_UNEMBED_STATE)


def get_vocab():
    return [
        {"token_id": token_id, "token": tokenizer.decode([token_id])}
        for token_id in range(model.cfg.d_vocab)
    ]
