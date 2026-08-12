import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "gpt2"
DEVICE = "cuda"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.float16
).to(DEVICE)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model.eval()


@torch.inference_mode()
def get_top_k_candidates(prefix_token_ids: list[int], top_k: int):
    input_ids = torch.tensor([prefix_token_ids], device=DEVICE)
    logits = model(input_ids).logits[0, -1]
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
