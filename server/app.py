"""FastAPI server: POST /translate returns the full X-Ray trace for a sentence.

    uvicorn server.app:app --port 8000
Env: XRAY_CKPT (default runs/base/best.pt), XRAY_SPM (default artifacts/spm.model),
     XRAY_WEB (optional built web/dist to serve as static files).
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402

from model.data import Tokenizer  # noqa: E402
from model.xray import load_model, positional_table, trace_sentence  # noqa: E402

torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

# On Lambda (the public deployment) the interactive API docs are switched off.
_public = bool(os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
app = FastAPI(
    title="Transformer X-Ray",
    docs_url=None if _public else "/docs",
    redoc_url=None if _public else "/redoc",
    openapi_url=None if _public else "/openapi.json",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def resources():
    ckpt = os.environ.get("XRAY_CKPT", str(ROOT / "runs" / "base" / "best.pt"))
    spm = os.environ.get("XRAY_SPM", str(ROOT / "artifacts" / "spm.model"))
    return load_model(ckpt), Tokenizer(spm)


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=300)
    beam_size: int = Field(default=4, ge=1, le=8)


@app.get("/api/health")
def health():
    model, _ = resources()
    return {"ok": True, "config": model.cfg.to_dict(), "params": model.n_params()}


@app.post("/api/translate")
def translate(req: TranslateRequest):
    model, tok = resources()
    text = req.text.strip()
    if not text:
        raise HTTPException(422, "Type a sentence to translate.")
    return trace_sentence(model, tok, text, beam_size=req.beam_size)


@app.get("/api/positional")
def positional(positions: int = 64):
    model, _ = resources()
    return positional_table(model, min(max(positions, 8), model.cfg.max_len))


class SPAStaticFiles(StaticFiles):
    """Serve the built web app; unknown paths like /explore fall back to index.html so the
    client-side router can open them (shared links must work when opened directly)."""

    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as e:
            p = path.replace("\\", "/")  # Starlette hands over OS-style paths
            if e.status_code != 404 or p.startswith(("api/", "data/", "assets/")) or "." in Path(p).name:
                raise
            return await super().get_response("index.html", scope)


web = os.environ.get("XRAY_WEB")
if web and Path(web).exists():
    app.mount("/", SPAStaticFiles(directory=web, html=True), name="web")
