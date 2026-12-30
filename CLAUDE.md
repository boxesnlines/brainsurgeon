# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

The v1 implementation described below exists and runs end-to-end (backend +
frontend). [SPEC.md](SPEC.md) remains the source of truth for the API
contract, node shape, and v1 scope — read it in full before making changes.
This file summarizes the parts most relevant to day-to-day implementation
decisions. Phase 2 (SPEC.md's "internal computation-path visualization") has
also started — logit lens is built; attention/activation-flow visualization
is not. Surgery mode's first real capability is also built: single-branch
weight editing (see "Surgery mode" below) — a real, persistent change to
the model, not a runtime hack. Whole-chain editing (boosting a full
multi-token target sequence) is deliberately not built yet.

To run it: `backend/` needs a gitignored `.venv` with a CUDA-enabled torch
build installed *before* the rest of `requirements.txt` (see the comment in
that file for the exact command — a bare `pip install torch` can silently
resolve to a CPU-only wheel on Windows). Then `uvicorn main:app --reload`
from `backend/` and `npm run dev` from `frontend/` (already has
`node_modules`) — or just run `dev.bat` from the repo root (double-click or
`.\dev.bat`), which opens both in separate windows in one step. There's no
root-level `package.json`; `npm` commands must run from inside `frontend/`.

## What this is

A tool that visualizes token-by-token generation paths through a local LLM
as a flow diagram: each generated token is a node, alternates the model
considered but didn't pick branch off and can be explored. v1 (generation-
path exploration) is done; Phase 2 (internal computation-path
visualization) has started with logit lens — clicking any node shows what
the model would have predicted at each intermediate layer. Surgery mode
can now actually edit its weights toward a chosen token at one branch point
(see "Surgery mode" below). Attention/activation-flow visualization and
whole-chain editing remain future work, explicitly out of scope now.

## Architecture

Two services, cleanly separated by an HTTP API — no shared code between
them:

- **`backend/`** — Python, FastAPI. Loads GPT-2 locally (`torch.float16`,
  CUDA) via **TransformerLens**'s `HookedTransformer`, not raw
  `transformers.AutoModelForCausalLM` — needed for hook access to
  intermediate residual streams (logit lens). Same underlying weights
  either way (verified this session: candidate probabilities match the old
  raw-`transformers` output closely — same top-k set/ranking, within ~1-3%
  relative). `HookedTransformer.from_pretrained` throws two warnings on
  load (deprecated in favor of `TransformerBridge`, and a reduced-precision
  notice suggesting `from_pretrained_no_processing`) — both are known and
  intentionally not acted on; see the comment in `model.py` for why. Its
  tokenizer also defaults `add_bos_token = True` (for TransformerLens's own
  `to_tokens()` convenience) — explicitly set back to `False` in `model.py`
  right after load, otherwise `/tokenize` silently prepends `<|endoftext|>`
  to every prompt (a real regression this session's swap introduced and
  initially missed, since `/expand`/`/logit_lens` take token ids directly
  and never call `tokenizer.encode()`, so they were unaffected and the bug
  stayed invisible until Surgery mode needed exact token sequences).
  **Stateless** for sessions/conversations/trees — every request carries
  full context, and don't add backend state to change that. Model
  *weights* are the one deliberate exception: Surgery mode mutates them in
  place (see below), which is expected Phase 3 behavior, not a violation
  of this principle.
- **`frontend/`** — React + React Flow (`@xyflow/react`) for the node/edge
  diagram, with a small custom layout (`src/layout.ts`, no dagre/elkjs) that
  keeps the prompt + greedily-chosen path on one straight horizontal row and
  stacks alternates below the node they branch from. **Owns the tree**:
  the frontend holds the full tree in memory and sends a complete token id
  prefix with every `/expand` call. This trades redundant compute (no
  KV-cache reuse across calls — see SPEC.md "Performance notes") for a much
  simpler backend. Don't add backend session state to fix this; it's a
  deliberate v1 tradeoff.

The API base URL must be a config value on the frontend, not hardcoded, but
don't read that as an assumption that the backend will eventually be hosted
remotely — it won't be. Surgery mode's paid tier needs direct access to a
model instance already running on the user's own hardware, so the planned
direction (see SPEC.md's "Product architecture for a paid Surgery mode
tier") is a single installed **Electron** desktop app bundling the frontend
and a local Python child process talking over IPC/a domain socket, not
HTTP — not a hosted webpage reaching into a tunneled or remote backend. The
config value stays useful for local dev flexibility regardless (e.g.
pointing at a different port); it's just not the seam that later
carries the product to "SaaS."

## Backend API contract

One primitive endpoint; the frontend orchestrates everything else
(initial generation, branch expansion) by calling it repeatedly.

`POST /expand` — given `prefix_token_ids` + `top_k`, run one forward pass
and return the top-k next-token candidates (`token_id`, decoded `token`,
`prob`, `logprob`).

- Decode candidate tokens with `tokenizer.decode([token_id])`, not
  `convert_ids_to_tokens` — this cleanly handles GPT-2 BPE's `Ġ`
  leading-space marker. Always keep `token_id` in the payload (needed for
  future fine-tuning work).
- CORS must be enabled (`CORSMiddleware`) since frontend/backend run on
  different origins in dev.
- `POST /tokenize` — implemented as the thin convenience endpoint SPEC.md
  left optional. Returns both `token_ids` and their individually-decoded
  `tokens` (each via `tokenizer.decode([token_id])`, same rule as
  `/expand`), since the frontend renders the prompt itself as tree nodes
  and needs display text per prompt token.
- `POST /logit_lens` — given `prefix_token_ids` + `top_k` (default 3, kept
  smaller than `/expand`'s since the frontend shows all layers at once),
  returns one entry per GPT-2 layer (`layer` index + top-k `candidates` in
  the same shape as `/expand`'s), each computed by applying the model's
  *own* final layer norm + unembedding to that layer's residual stream —
  the standard logit-lens technique, and an approximation (the final layer
  norm was only ever trained for the true final layer, not intermediate
  ones). The last layer's top candidate should closely match `/expand`'s
  top candidate for the same prefix, since both represent the true final
  prediction — useful as a quick sanity check if this endpoint is touched.
- `POST /surgery/boost`, `POST /surgery/reset`, `GET /vocab` — Surgery
  mode's weight-editing primitives. Namespaced under `/surgery/` since these
  mutate shared model state, breaking from every other endpoint here.
  `boost` takes `prefix_token_ids`, `target_token_id`, and an optional
  `target_prob` (default 0.8, must be in (0,1) — 422 otherwise; an empty
  prefix is a 400) and returns `prob_before`/`prob_after` of the target at
  that exact branch point. See "Surgery mode" below for what it actually
  does; `reset` restores the
  snapshot taken at load time; `/vocab` (not surgery-namespaced — a generic
  capability, not an action) returns every token id's decoded text once,
  for the frontend's token browser.

## Frontend data model

`TokenNode`: `id` (`${parentId}_${token_id}`, or `prompt_${i}` for prompt
tokens), `token`, `token_id`, `prob`, `logprob`, `parent_id`, `on_path`
(baked in at creation — true if this was the strategy's chosen candidate
at generation time; never mutated afterward), `depth`, `kind`
(`"prompt" | "generated"`).

- The prompt itself is represented as a chain of `kind: "prompt"` nodes
  (`parent_id` links them in sequence, first one's `parent_id` is `null`),
  so the tree's root is always a prompt node and `getPrefixTokenIds` can
  reconstruct the full prefix by walking `parent_id` alone — no separate
  prompt-token-ids side channel. Prompt nodes aren't interactive (`App.tsx`'s
  click handler ignores anything but `kind: "generated"`) and render with
  distinct styling; they don't have real `prob`/`logprob` (placeholder
  `prob: 1, logprob: 0`).
- Initial generation: repeatedly call `/expand` with the growing prefix;
  `chooseCandidateIndex` (see decoding strategy convention below) decides
  which candidate becomes the next path node (`on_path: true`), the full
  candidate list is stored as that node's sibling alternates. Generated
  nodes' `depth` is offset by the prompt's length, so prompt and generated
  columns share one contiguous x-axis in the layout.
- **Selected path** (`selectedTipId` in `App.tsx`) is a separate, mutable
  concept from the baked `on_path` flag — it's the id of whichever node is
  currently the tip of the "chosen" path, defaulting to the tip of the
  initial generation walk. `getPathNodeIds(selectedTipId, nodes)` (in
  `tree.ts`) derives the full active path by walking `parent_id`; this is
  the seam Surgery mode will read from (`getPrefixTokenIds(selectedTipId,
  nodes)` gives that path's token id sequence). Don't be tempted to make
  clicking a node mutate stored `on_path` flags directly — keeping the
  baked flag immutable and deriving the active path separately is what
  lets a user click back onto the original generation's path and get it
  highlighted correctly again, with no history-tracking needed.
- Branch click (`handleNodeClick`): always calls `setSelectedTipId(nodeId)`
  immediately, making the clicked node the new path tip — whether or not
  it already has children. Only if it doesn't (`hasChildren` false) does
  it also walk the prefix and call `/expand` to reveal one level of new
  children; already-expanded nodes (including the original path's own
  nodes) just get reselected with no extra fetch. Do not auto-continue
  generation past a freshly revealed level without another explicit user
  action (see Open questions #3 in SPEC.md).
- `FlowCanvas.tsx` derives three render states per generated node by
  comparing the baked `on_path` flag against `selectedTipId`'s current
  path (`isSelected` / `isSuperseded = !isSelected && node.on_path` /
  plain alternate) — see its top-of-file comments for exactly how. It also
  filters which nodes render at all via `tree.ts`'s `isVisibleNode`: a
  node stays visible if it's a prompt, on the currently selected path,
  part of the original generated spine (kept as a full grayed-out trace no
  matter how deep once superseded — this is deliberate, not a bug), or a
  live alternative branching directly off the currently selected path.
  Alternatives hanging off an abandoned branch are hidden until that
  branch is reselected. Positions are intentionally decoupled from
  selection: `layoutTree` still runs on each node's baked `on_path` (only
  the visibility-filtered node set changes), so clicking a node recolors
  it in place rather than reshuffling the diagram around it — the spine
  stays pinned to the original generated walk regardless of what's
  currently selected.
- Full-tree re-render on every change is fine at this scale; no need for
  incremental patching.

## UI modes

The app has two modes (`Mode` in `src/types.ts`, state lives in `App.tsx`):
"X-Ray" (inspect only — current/default, blue theme) and "Surgery" (adds
the weight-editing panel and a Reset model control — see "Surgery mode";
red theme). Toggled via `ModeToggle` in the header.

- Theming is driven entirely by CSS: `data-mode={mode}` on the root `.app`
  div, with `[data-mode="xray"|"surgery"]` rules in `index.css` retargeting
  `--accent`/`--edge-on-path`/`--node-on-path-border` to
  `--brand-blue`/`--brand-red`. Every mode-colored element (spinner,
  on-path node border, on-path edge stroke, toggle's active pill) already
  keys off those variable names — don't hardcode colors per-mode in
  components, just make sure new mode-sensitive UI reads the same
  variables instead of introducing parallel ones.
- Switching mode triggers a brief full-screen black flash
  (`.mode-transition-overlay`, `MODE_TRANSITION_MS` in `App.tsx`, kept in
  sync with the `mode-flash` keyframe duration in `App.css`) — the mode
  state (and thus the new theme) is already applied underneath before the
  flash fades out, so it reads as a reveal, not a jump-cut.
- `canAccessSurgeryMode` in `App.tsx` is the deliberate seam for future
  paid-tier gating (see SPEC.md Phase 3) — real `useState`, not a hardcoded
  bypass, but still defaults to `true` (no real billing exists yet; a
  placeholder toggle near `ModeToggle` lets it be switched off). If access
  is revoked while already in Surgery mode, an effect snaps `mode` back to
  `"xray"` immediately. Don't build actual auth/license-check UI until
  asked; when it's time, that toggle's state source is the one thing to
  replace.

## Logit lens

Clicking any node (prompt or generated) opens a side panel
(`LogitLensPanel.tsx`) showing what the model would have predicted next at
each of GPT-2's 12 layers, fetched from `/logit_lens`. This is a separate,
additive concern from path selection, tracked with its own state in
`App.tsx` (`inspectedNodeId`, `logitLensLayers`, etc.) rather than reusing
`selectedTipId` — inspecting a node doesn't change the chosen path.

- `handleNodeClick` calls the new `handleInspect(nodeId)` unconditionally
  (any `kind`), *then* falls through to the existing generated-only
  path-selection/expand logic. Prompt nodes now stop being fully inert —
  they were relaxed from "click does nothing" to "click opens the
  inspector, nothing else" specifically for this, since logit lens is
  well-defined for any position (it's "what comes next from here," which a
  prompt token has too) even though prompt nodes still aren't part of
  path-selection.
- `handleInspect` guards against stale responses with `inspectRequestRef`
  (a ref, not state, so it's readable synchronously when a late response
  lands) — clicking through several nodes quickly before an earlier
  `/logit_lens` call resolves must not let that late response clobber
  newer panel state.
- `formatToken` (token display formatting — strip newlines to `↵`) was
  extracted from `TokenNodeComponent.tsx` into `components/tokenFormat.ts`
  so `LogitLensPanel` doesn't duplicate it.

## Surgery mode

Surgery mode's first real capability (SPEC.md's "surgically target specific
token branches," not broad repetitive retraining): pick a node, pick any
vocab token via a full-text `TokenBrowser`, and edit the model's weights so
that token reaches `target_prob` (default 0.8) at exactly that branch point.
It's a real, persistent weight change, not a runtime logit hack, so it
visibly changes every later `/expand`/`/logit_lens` call.

- **What `boost_token()` (`model.py`) does**: a closed-form rank-one edit to
  *one column* of `model.unembed.W_U` — the boosted token's output
  embedding — and nothing else: no other token's column, no `b_U`, no
  earlier layer. (`ln_final` has zero learnable parameters — TransformerLens's
  default load folds LayerNorm's scale/bias into `unembed` — so `unembed` is
  genuinely the entire "final readout.") The column moves along
  `(C + ridge·I)⁻¹ k`, where `k` is the branch point's final-layer state and
  `C` is the covariance of ordinary contexts, scaled so the target hits
  `target_prob` there. This is the ROME/MEMIT family SPEC.md's Phase 3
  names. It is **not** gradient descent anymore — see the next bullet.
- **Why not gradient descent (don't go back to it without reading this)**:
  the first version was Adam on `W_U` + `b_U` with a cross-entropy loss. It
  worked on the one branch point and wrecked everything else: after one
  "mat" boost, `" mat"` became the top-1 prediction at 82 of 99 unrelated
  held-out positions, and regenerating from "The cat sat" gave "mat mat mat…".
  Three compounding causes, all measured: (1) final-layer states at
  different positions are ~87–93% cosine-similar (a huge shared component —
  mean state norm 24.8 of a typical 27.7), so any update shaped like one
  state moves the token almost equally everywhere; (2) Adam nudges every
  weight by ~`lr` per step regardless of relevance; (3) `b_U` is a global
  bias, so touching it spills everywhere by definition. Whitening by
  context covariance fixes (1); editing one column fixes (2) and (3). The
  same measurement now gives 4/149 flips, and a second unrelated edit
  ("The capital of France is" → Lyon) gave 0/149.
- **Preservation context**: `C` comes from `context_bank.py` (30 ordinary
  sentences, computed once at import into `_BANK_COV`) plus, per call, the
  neighboring positions of the edited sentence itself — the earlier
  positions, and the one right after the boosted token (weighted ×5, which
  measurably helps). This is why boosting "mat" doesn't make the next
  position say "mat" again. The bank deliberately avoids the demo prompt.
  A larger bank (2,100 model-sampled states) was tried and did *not* help
  (+6.65 → +6.44 logit spill) while costing ~95 s to build — don't bother.
- **Honest limits — worth telling a presenter**: the edit generalizes to
  contexts the *output layer cannot tell apart* from the edited one. The 4
  flips are all "…on the ___" contexts (sat/slept/sat down on the) where
  "mat" is plausible; and "The capital of Germany is" moves +7.2 logit for
  Lyon, about as much as the edited "France is" context, because those two
  states barely differ at this layer. Going tighter means editing a deeper
  layer's MLP (full ROME), a much bigger piece of work. Also: a token
  boosted to 0.8 then makes *repeats* of itself likelier in later,
  structurally similar contexts (e.g. "Lyon, and Lyon is": p 0.003 → 0.74)
  — partly GPT-2's own repetition habit, partly this.
- **Chaining works**: boosting "mat" and then "." after "mat" gives "The cat
  sat on the mat." and the first edit survives the second (the second
  call's neighbors include the first edit's context, so it's preserved).
  Edits accumulate; `reset_model()` restores `unembed`'s exact pristine
  `state_dict()` (snapshotted at load; verified bit-for-bit).
- **Frontend**: `App.tsx`'s `handleBoost` calls `boostToken()` then
  immediately refetches and calls `tree.ts`'s `replaceChildren` (not a
  merge) on the boosted node — a stale, no-longer-top-k alternate can't
  linger showing outdated probabilities. `replaceChildren` also replaced
  the old inline merge logic in `handleNodeClick`'s branch-expand path,
  since "no existing children" makes replace behave identically to a plain
  add — one helper, two call sites, not duplicated logic. Known gap, not
  solved: a removed stale child's own deeper-explored descendants (if any)
  become orphaned from the tree.

## Conventions / decisions already made

Where SPEC.md left an "open question," it also names the recommended
default — use these unless told otherwise, and flag any deviation back to
the user rather than silently picking something else:

- Decoding strategy for the main path is user-selectable (`DecodingStrategy`
  in `src/types.ts`, dropdown in `App.tsx`'s form): "Greedy" (argmax,
  default) or "Top-k sampling" (temperature-weighted sample over the same
  top-k candidate pool already shown as alternates — not full-vocabulary
  sampling). Selection logic lives in `src/decoding.ts`
  (`chooseCandidateIndex`), entirely client-side — no backend change was
  needed since temperature doesn't reorder top-k by logit, only reweights
  which one gets picked, so the existing `/expand` response already has
  everything required. Beam search was discussed as a further decoding
  option but not yet built — it doesn't fit this one-call-per-step
  frontend-side pattern as directly (needs multiple concurrent
  prefixes/cumulative scores), so treat it as a separate, larger follow-up
  rather than extending `decoding.ts`.
- `top_k`: default 5, but an easily-adjustable constant/parameter — also
  doubles as the sample pool size when "Top-k sampling" is selected.
- Branch click reveals one level only; further expansion needs another
  explicit user action.
- `max_new_tokens`: modest default (30–50), user-configurable in the UI.
- Layout: SPEC.md recommended `dagre` first, `elkjs` only if inadequate;
  in practice generic dagre couldn't hold the main path to a straight row,
  so `src/layout.ts` is a small bespoke column/row layout instead (no
  external layout library). Revisit only if the tree shape gets much less
  regular than "one spine + shallow alternate branches."

## Explicitly out of scope for v1

Don't build these even if adjacent work makes them tempting: Colab
hosting/tunneling, instruction-tuned/larger models or chat templates,
KV-cache optimization across `/expand` calls, multi-user sessions/auth,
any server-side or disk persistence of the tree.
