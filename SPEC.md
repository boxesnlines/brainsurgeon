# Boxes'n'Lines BrainSurgeon — v1 Spec

## Project description

Educational & analysis tool that visualizes paths through LLM models and
allows users to explore alternate possible responses. Stretch goals extend
into fine-tuning: adjusting weights on particular pathways, or removing
paths altogether.

This spec covers **v1 only**: generation-path exploration (Phase 1 of the
broader vision — see "Future phases, explicitly out of scope" below).

## v1 goal

A user enters a prompt. The tool generates a response token-by-token from a
local LLM and renders it as a flow diagram: each token is a node, connected
in sequence along the path the model actually took. At any node, the user
can see (and click into) the alternate tokens the model considered but
didn't choose, branching off into a new path from that point.

## Architecture

**Two services, cleanly separated by an HTTP API:**

- **Backend**: Python, FastAPI, loads a HuggingFace `transformers` model
  locally and serves next-token predictions.
- **Frontend**: React + React Flow (`@xyflow/react`) for the node/edge
  diagram, with `dagre` (or `elkjs` if dagre's layout proves inadequate)
  for automatic left-to-right tree layout.

The two communicate over a small JSON API. The backend is stateless — it
does not track sessions, conversations, or trees. The frontend owns the
full tree in memory and always sends complete context (a token id prefix)
with each request. This trades a little redundant compute (see
"Performance notes" below) for a much simpler backend.

Design the API base URL as a config value (not hardcoded), so the backend
can later run somewhere other than localhost (e.g. a tunneled Colab
notebook) without frontend changes. **Do not build Colab support in v1** —
just don't paint us into a corner.

## v1 model target

- **Model**: `gpt2` (124M param base model) from HuggingFace.
- **Hardware**: local NVIDIA GPU (CUDA).
- **Precision**: `torch.float16`.
- GPT-2 is a **base model, not instruction-tuned** — no chat template
  needed. The prompt is just raw text tokenized directly. (This will change
  when/if we move to instruct models later — flag it there, not now.)

```python
device = "cuda"
model = AutoModelForCausalLM.from_pretrained(
    "gpt2", torch_dtype=torch.float16
).to(device)
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model.eval()
```

## Backend API contract

One primitive endpoint. Everything else (initial generation, branch
expansion) is orchestrated by the frontend calling this repeatedly.

### `POST /expand`

Given a prefix of token ids, run one forward pass and return the top-k
candidates for the next token.

**Request:**
```json
{
  "prefix_token_ids": [464, 3797, 3332],
  "top_k": 5
}
```

**Response:**
```json
{
  "candidates": [
    { "token_id": 319, "token": " sat", "prob": 0.42, "logprob": -0.87 },
    { "token_id": 4966, "token": " ran", "prob": 0.19, "logprob": -1.66 },
    { "token_id": 11687, "token": " jumped", "prob": 0.11, "logprob": -2.21 },
    { "token_id": 373, "token": " was", "prob": 0.08, "logprob": -2.53 },
    { "token_id": 550, "token": " had", "prob": 0.06, "logprob": -2.81 }
  ]
}
```

**Implementation notes:**
- One forward pass: `model(input_ids)`, softmax the logits at the last
  position, `topk(top_k)`.
- **Token decoding**: use `tokenizer.decode([token_id])` for the `token`
  string in each candidate, not `convert_ids_to_tokens`. GPT-2's BPE
  tokenizer represents leading spaces with a `Ġ` marker internally (e.g.
  the raw token for `" cat"` is `Ġcat`) — `decode()` handles this
  conversion cleanly so the frontend never has to deal with it. Keep
  `token_id` in the payload regardless, since it'll matter for future
  fine-tuning work.
- CORS: enable `CORSMiddleware` on the FastAPI app (frontend and backend
  run on different origins/ports in dev).

## Frontend behavior

The frontend owns the tree data structure and drives everything by calling
`/expand`.

### Node shape

```ts
type TokenNode = {
  id: string;            // unique, e.g. `${parentId}_${token_id}`
  token: string;          // decoded display string
  token_id: number;
  prob: number;
  logprob: number;
  parent_id: string | null;
  on_path: boolean;       // true if part of the currently-selected/main sequence
  depth: number;
};
```

### Initial generation

On submitting a prompt:
1. Tokenize the prompt (frontend can call a small `/tokenize` helper
   endpoint, or the backend can accept raw prompt text on a separate
   `/generate/start` convenience endpoint that just wraps tokenization +
   the first `/expand` call — implementer's choice, keep it thin).
2. Repeatedly call `/expand` with the growing prefix, each time:
   - Take the top candidate (see "Open question: sampling strategy" below)
     as the next path token, mark `on_path: true`.
   - Store the full candidate list as that node's alternates (siblings,
     `on_path: false` except the chosen one).
3. Stop at EOS token or a configured `max_new_tokens`.

### Branch expansion (click on an alternate node)

1. Build the prefix: walk up from the alternate node's parent, collecting
   the `token_id` chain, then append the clicked node's own `token_id`.
2. Call `/expand` with that prefix to reveal the new node's own alternates.
3. Render the new node connected to its parent; this becomes the new
   "tip" the user can continue exploring from.

### Rendering

- React Flow nodes, laid out left-to-right via dagre/elkjs.
- Solid edges along the traversed/selected path; dotted or visually
  de-emphasized edges/nodes for unexplored alternates.
- Custom node component: token text, probability shown as color intensity
  or a small bar, full logit/prob detail on hover.
- Full-tree re-render is fine at this scale — no need for incremental
  patching.

## Performance notes (not required for v1, don't build preemptively)

Because the backend is stateless and recomputes the full forward pass on
every `/expand` call, generating a sequence of length *n* one token at a
time costs O(n²) total compute across the calls (no KV-cache reuse between
requests). At GPT-2 scale on a CUDA GPU this will not be noticeable. If it
ever becomes a bottleneck (larger models, longer sequences), the fix is
caching `past_key_values` keyed by node id so a child node's forward pass
only needs to process its one new token. This is a deliberate v1
simplification, not an oversight — don't implement the cache unless a real
performance problem shows up.

## Repo structure

Suggested layout under `C:\Dev\.Independent\BrainSurgeon`:

```
BrainSurgeon/
├── backend/
│   ├── main.py           # FastAPI app, /expand endpoint
│   ├── model.py          # model/tokenizer loading
│   ├── requirements.txt  # fastapi, uvicorn, transformers, torch, accelerate
│   └── ...
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── components/   # TokenNode, FlowCanvas, etc.
│   │   ├── api.ts        # /expand client, config for API base URL
│   │   └── ...
│   ├── package.json      # react, @xyflow/react, dagre
│   └── ...
├── CLAUDE.md              # optional: short persistent conventions file
└── SPEC.md                 # this file
```

## Non-goals for v1 (explicitly out of scope)

- Colab hosting/tunneling (design stays portable, but don't build it)
- Instruction-tuned or larger models, chat templates, special-token handling
- KV-cache optimization (see Performance notes)
- Multi-user sessions or auth
- Any persistence (tree exists only in frontend memory per browser session)

## Future phases (context only, not to be implemented now)

- **Phase 2 — internal computation-path visualization**: attention/
  activation flow through layers, logit-lens-style intermediate
  predictions. Likely requires `TransformerLens` rather than raw
  `transformers` for clean hook points.
- **Phase 3 — stretch: intervention/editing**: head/neuron ablation, path
  patching, LoRA fine-tuning or weight-editing (ROME/MEMIT) on specific
  pathways identified in Phase 2.
- **Product architecture for a paid "Surgery mode" tier**: Surgery mode's
  value is applying fine-tuning directly to the model instance already
  running on the user's own hardware — not a swappable cloud-hosted model —
  so local compute access is a hard product requirement, not an
  implementation detail. The planned shape is a single installed **Electron**
  desktop app bundling both halves, not a hosted webpage talking to a local
  server:
  - The existing React/Flow frontend loads from local files (`file://` /
    Electron's `loadFile`), not a hosted domain — almost all of Phase 1's UI
    code carries forward unchanged; only `api.ts`'s transport moves from
    `fetch()` over HTTP to an IPC call via Electron's `contextBridge`.
  - The Python/PyTorch backend runs as a child process communicating over a
    Unix domain socket / Windows named pipe (or a library like
    `node-ipc`/`zerorpc`), not a TCP port — avoids local port conflicts
    entirely, rather than hardening the existing `/expand`-over-HTTP
    transport to survive them.
  - "Paid product" becomes an account/licensing API the desktop app checks
    (system-browser OAuth or a license key, periodic re-validation), the
    same pattern JetBrains/Sketch-style paid desktop tools use — not a
    real-time relay routing every generation call through the cloud.
    Generation stays fully local, exactly as fast as v1.
  - Electron was chosen over Tauri specifically for this app: the installer
    is dominated by the multi-GB Python/CUDA/PyTorch/model-weight payload
    regardless of web-shell choice, so Tauri's smaller-bundle advantage
    doesn't pay off here, while Electron has much deeper precedent for
    bundling a Python subprocess as a local sidecar over IPC.

## Open questions for implementation

These weren't fully pinned down in planning — pick sensible defaults and
flag them back to the user rather than blocking:

1. **Sampling strategy for the main path**: greedy (always argmax) vs.
   temperature/top-p sampling. Greedy is simpler and more reproducible;
   recommend defaulting to greedy for v1 and exposing temperature as a
   later parameter.
2. **`top_k` default**: not firmly fixed in planning; 5 was used in
   examples throughout this spec. Reasonable default, but should be an
   easily-adjustable constant/parameter, not hardcoded deep in logic.
3. **Auto-continue after a branch click**: does clicking an alternate node
   just reveal its immediate children (one more `/expand` call), or does
   it auto-generate several more tokens forward along that branch before
   stopping? Recommend starting with "reveal one level, user clicks again
   or presses a 'continue' control to go further" — simpler interaction
   model, avoids surprising the user with a sudden burst of new nodes.
4. **`max_new_tokens` default** for initial generation: pick something
   modest (e.g. 30–50) to keep the initial tree readable; make it
   user-configurable in the UI.
5. **dagre vs elkjs**: start with dagre (simpler, likely sufficient at v1
   tree sizes); revisit only if layout quality becomes a problem.
