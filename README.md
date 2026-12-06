# Transformer X-Ray

A Transformer written from *Attention Is All You Need* (Vaswani et al., 2017) in plain PyTorch,
trained to translate German to English, with an interactive visualizer that opens up every
attention head, the positional encodings and the beam search.

**Live demo: [main.d2tjl90ztqg944.amplifyapp.com](https://main.d2tjl90ztqg944.amplifyapp.com)**
(the first sentence after a quiet spell takes a few seconds while the model server wakes up).

- **No shortcuts in the model.** Scaled dot-product attention, multi-head attention, sinusoidal
  positions, post-LayerNorm residual blocks, tied embeddings, the Noam learning-rate schedule,
  label smoothing and beam search with a length penalty are all written by hand
  (`model/`). Tests check the attention against `torch.nn.functional.scaled_dot_product_attention`.
- **Every forward pass can record itself.** Each attention call writes its weights into a trace,
  which the server returns as JSON and the web app draws.
- **The visualizer works offline.** Traces for six example sentences are bundled with the site,
  so the demo runs even when the model server is asleep.

## What you can do in the X-Ray

| View | What it shows |
| --- | --- |
| Heads | Every head in every layer as a heatmap. Hover a token and its row lights up in all heads at once. Open a head as a matrix or as token-to-token lines, and pin one to compare. Each head is tagged by a measured pattern (previous token, end of sentence, broad, focused). |
| Alignment | The German sentence above the English, joined by cross-attention curves. Step through decoding one token at a time. |
| Beam search | The search tree, played step by step: kept beams, pruned candidates and the chosen path. |
| Positions | The sine and cosine table, any dimension's wave, and how alike each position is to every other. |
| Model map | The paper's Figure 1, redrawn as the navigation. |

Every state lives in the URL, so a link opens the exact head and step you were looking at.
Keyboard: `/` sentence, `1`–`4` views, `j`/`k` layer, `h`/`l` head, `Space` play, `←`/`→` step, `?` help.

## Results

| | |
| --- | --- |
| Model | 3 encoder + 3 decoder layers, 8 heads, d_model 256, d_ff 1024 |
| Parameters | 7,577,600 |
| Data | Multi30k De→En, 29,000 training pairs, BPE vocabulary of 8,000 shared pieces |
| Training | 12 epochs (2,724 steps), batch 128, Noam schedule with 800 warmup steps, label smoothing 0.1 |
| Hardware | NVIDIA T4 (Kaggle, free tier), 6 minutes |
| Best validation loss | 1.660 |
| **Test BLEU (sacreBLEU, beam 4)** | **39.9** |

The same model trained on a laptop CPU (78 minutes) reached 39.3 BLEU.

Sample translations from the final checkpoint (beam 4):

| German | Model output |
| --- | --- |
| Ein Mann fährt Fahrrad. | A man is riding a bicycle. |
| Zwei Hunde spielen im Schnee. | Two dogs are playing in the snow. |
| Eine Frau liest ein Buch im Park. | A woman is reading a book at the park. |
| Drei Männer stehen vor einem roten Gebäude. | Three men are standing in front of a red building. |

Averaged over every layer and head, cross-attention lines up the words without ever being told
to: *man* looks at *Mann*, *riding* at *fährt*, *bicycle* at *Fahrrad*. Most decoder self-attention
heads settle on the first token, the "attention sink" pattern seen in larger models too.

**Limits.** Multi30k is 29,000 photo captions, so the model translates descriptions of scenes well
and everyday conversation poorly ("Ich heiße James" has no counterpart in its training data). The
site measures this: each translation carries the model's confidence, the geometric mean of its
per-word probabilities. Test-set captions score a median of 0.70, with 95% above 0.45, while
conversational sentences scored 0.24 to 0.44. Below 0.45 the tool says the model is unsure and
suggests a scene to try instead.

### Ablations

A small version of the paper's Table 3. Each row is the base model trained again from scratch with
one choice changed: same data, tokenizer, seed, schedule and 12 epochs, all on the same T4 GPU.

| Run | Change | Test BLEU | vs. base | Val loss |
| --- | --- | ---: | ---: | ---: |
| base | 8 heads, sinusoidal positions, label smoothing 0.1 | **39.87** | | 1.660 |
| heads-4 | 4 heads (d_k 64) | 39.66 | −0.21 | 1.661 |
| learned-pos | learned position embeddings | 39.24 | −0.63 | 1.709 |
| heads-16 | 16 heads (d_k 16) | 39.07 | −0.80 | 1.698 |
| no-ls | no label smoothing | 38.29 | −1.58 | 1.717 |
| heads-1 | 1 head (d_k 256) | 37.84 | −2.03 | 1.694 |

What it shows, in line with the paper:
- **One head is clearly worse** (−2.0 BLEU), the largest drop. Splitting attention into several heads
  matters more than how many there are: 4 and 8 heads are within noise of each other, and 16 heads
  with only 16 dimensions each starts to lose.
- **Learned and sinusoidal positions are close** (−0.6), as the paper found (25.7 vs. 25.8 BLEU).
  Sinusoids get there with no parameters.
- **Label smoothing helps** (+1.6 BLEU with it).

Each configuration was trained once (one seed), so differences under about 0.5 BLEU should be read
as ties.

## Run it

```bash
git clone https://github.com/Rajde13/Transformer-X-Ray.git && cd Transformer-X-Ray
pip install -r requirements.txt
python -m pytest tests                       # model tests
python train.py --run base                   # trains and writes runs/base/
python scripts/export_traces.py --run base   # bundles example traces into the web app

uvicorn server.app:app --port 8000           # live trace API (terminal 1)
cd web && npm install && npm run dev         # site at http://localhost:5173 (terminal 2)
```

Without the API running, the site still works on the six bundled example sentences; typing a new
sentence needs the API.

To serve the built site and the API from one process, as the deployed version does:

```bash
cd web && npm run build && cd ..
XRAY_WEB=web/dist uvicorn server.app:app --port 8000   # PowerShell: $env:XRAY_WEB="web/dist"; uvicorn ...
```

### Ablations on a free GPU

`python scripts/run_ablations.py` trains the base model and all five ablations in turn and packs
`ablation-results.zip`. To run it on Kaggle's free GPU, `python scripts/make_kaggle_bundle.py` builds
an upload zip (code, tokenizer and data) and a notebook; [kaggle/README.md](kaggle/README.md) has the
steps. The whole set takes about 35 minutes on a T4.

## Layout

```
model/        attention, layers, transformer, decoding, data, trace builder
train.py      training with the paper's schedule; writes checkpoints and metrics
server/       FastAPI: /api/translate, /api/positional
scripts/      trace export, ablation runner, Kaggle bundle
web/          React + Vite + D3 visualizer (Hallmark "Midnight" theme)
tests/        model tests
```
