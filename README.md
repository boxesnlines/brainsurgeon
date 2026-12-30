# BrainSurgeon

See how a language model picks its words, then change its mind.

BrainSurgeon runs GPT-2 on your own computer and draws what it writes as a
branching diagram, one token per node. It is a teaching tool from
Boxes'n'Lines, built to make the inside of an LLM something you can look at.

## What you can do

- **Follow the path.** Type a prompt and watch the response laid out token by
  token, with the alternatives the model considered and how likely each was.
- **Take a different branch.** Click any alternative to make it the chosen path.
- **Look inside (logit lens).** Click a token to see what the model would have
  predicted after each of its 12 layers.
- **Operate (Surgery mode).** Pick a branch point and any word in the
  vocabulary, and edit the model so it chooses that word there.

## Running it

You need Python (tested with 3.13), Node.js 20.19+ or 22.12+, and Git. An NVIDIA
GPU is used if you have one, but is not required. It has been tested on Windows
only.

```bash
git clone https://github.com/boxesnlines/brainsurgeon.git
cd brainsurgeon
```

**Backend**, in one terminal:

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
# NVIDIA GPU only, before the next line:
# pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
uvicorn main:app
```

The first start downloads GPT-2 (about 550 MB).

**Frontend**, in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Then open <http://localhost:5173>. On Windows, once both are set up, `dev.bat`
starts them together.

Run it on your own machine only. The backend has no login and accepts requests
from any web page open in your browser, including ones that edit the model.

## Try this

1. Click **Generate** with the prompt `The cat sat`. GPT-2 writes
   "The cat sat on the floor, and the cat was still asleep…"
2. Switch to **Surgery**.
3. Click the `the` node that follows `on`.
4. In the side panel, scroll down to **Fine-tune this branch**, search for `mat`
   and pick the entry with a leading space. Click **Boost**. The chance of "mat"
   at this point goes from 0.4% to 80%.
5. Click **Generate** again: "The cat sat on the mat, and the cat sat…"
6. Now click the `mat` node, boost `.` the same way, and generate once more to
   get "The cat sat on the mat."
7. **Reset model** puts everything back.

## What Boost actually does

GPT-2 reads your sentence and arrives at a list of 768 numbers, a kind of
fingerprint of "what should come next". Every word in its vocabulary has its own
768 numbers, and a word scores highly when the two match.

Boost changes the 768 numbers belonging to **one word**, so that they match this
fingerprint. Nothing else in the model changes.

The care is in not making them match *every* fingerprint. Fingerprints from
ordinary sentences are very alike, so the obvious edit makes the word win almost
everywhere. An early version of this tool did exactly that and wrote "mat mat
mat". The edit is therefore shaped to cancel out on a set of ordinary sentences
and add up on yours.

In technical terms it is a closed-form, rank-one edit to one column of the
unembedding matrix, along `(C + λI)⁻¹k`, where `k` is the final-layer state at
the branch point and `C` is the covariance of states from ordinary text. It is
related to the ROME and MEMIT model-editing methods, applied at the output layer.
It is not gradient-descent training. See `boost_token` in
[backend/model.py](backend/model.py).

### Its limits

- Sentences the output layer cannot tell apart change together. Teaching it that
  "The capital of France is" continues with "Lyon" also pushes Germany's capital
  towards Lyon.
- A boosted word can become more likely to repeat later in similar sentences.
- Edits last until you press Reset or stop the backend. Nothing is saved.

GPT-2 was trained on text from the web and can produce offensive or false
output.

## Built with

[GPT-2](https://huggingface.co/openai-community/gpt2),
[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens),
[FastAPI](https://fastapi.tiangolo.com/), [React](https://react.dev/) and
[React Flow](https://reactflow.dev/).

## Licence

The code is released under the [MIT licence](LICENSE). The Boxes'n'Lines name and
logo are not covered by it.
