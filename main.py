import io
import json
import shutil
import subprocess
from typing import Optional

import numpy as np
import torch
import torchaudio

# ---- PATCH: add list_audio_backends if missing (Windows + PyTorch 3.13 fix) ----
if not hasattr(torchaudio, "list_audio_backends"):
    def _list_audio_backends():
        # Minimal placeholder – SpeechBrain just needs this to exist.
        return ["sox_io"]
    torchaudio.list_audio_backends = _list_audio_backends
# -------------------------------------------------------------------------------

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from speechbrain.inference import EncoderClassifier  # new non-deprecated import
import uvicorn

app = FastAPI(
    title="Eventib Voice Service",
    description="Embeddings + comparison for Eventib Voice Pass",
    version="1.0.0",
)

# Allow Laravel / scanner to talk to this (you can tighten this later)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # TODO: restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier: Optional[EncoderClassifier] = None


@app.on_event("startup")
def load_model():
    """
    Load the SpeechBrain speaker recognition model once at startup.
    """
    global classifier
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb",
    )
    print("✅ Voice model loaded")


def _load_audio_to_tensor(file_bytes: bytes, target_sample_rate: int = 16000) -> torch.Tensor:
    """
    Decode arbitrary input audio (webm, mp3, wav, etc.) into a mono tensor [1, T]
    at target_sample_rate using ffmpeg CLI instead of torchcodec/torchaudio.load.

    This completely avoids the TorchCodec DLL compatibility problem.
    """
    import os

    # Use explicit ffmpeg path (systemd PATH is missing it)
    ff_path = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    print("Voice service: ffmpeg path =", ff_path)

    if not ff_path or not os.path.exists(ff_path):
        raise HTTPException(
            status_code=500,
            detail="ffmpeg is not installed or not in PATH. Please install ffmpeg and try again.",
        )

    # Use ffmpeg to convert input to raw 16-bit PCM, mono, target_sample_rate
    try:
        proc = subprocess.run(
            [
                ff_path,                # <— use full path here
                "-i", "pipe:0",         # input from stdin
                "-f", "s16le",          # raw 16-bit PCM
                "-ac", "1",             # mono
                "-ar", str(target_sample_rate),  # sample rate
                "pipe:1",               # output to stdout
            ],
            input=file_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to run ffmpeg: {e}")


    if proc.returncode != 0:
        # Include a small slice of stderr for debugging (but not the whole thing)
        err_msg = proc.stderr.decode(errors="ignore")
        err_msg_short = err_msg[:300]
        raise HTTPException(
            status_code=400,
            detail=f"ffmpeg could not decode audio (code {proc.returncode}): {err_msg_short}",
        )

    raw_audio = proc.stdout
    if not raw_audio:
        raise HTTPException(status_code=400, detail="ffmpeg produced no audio data")

    # Convert raw 16-bit little-endian PCM -> float32 numpy in [-1, 1]
    audio_np = np.frombuffer(raw_audio, dtype="<i2").astype("float32")
    audio_np /= 32768.0

    # Shape to [1, T] for mono waveform
    waveform = torch.from_numpy(audio_np).unsqueeze(0)
    return waveform


def _audio_to_embedding(file_bytes: bytes) -> np.ndarray:
    """
    Convert raw audio bytes to a 1D numpy embedding vector.
    """
    if classifier is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    waveform = _load_audio_to_tensor(file_bytes, target_sample_rate=16000)

    # [batch, time] -> embeddings
    with torch.no_grad():
        emb = classifier.encode_batch(waveform)
        emb = emb.squeeze().cpu().numpy().astype("float32")  # [D]

    return emb


def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Cosine similarity between two 1D numpy vectors.
    """
    v1 = vec1.astype("float32")
    v2 = vec2.astype("float32")

    denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0:
        return 0.0

    return float(np.dot(v1, v2) / denom)


@app.post("/embed")
async def embed(audio: UploadFile = File(...)) -> dict:
    """
    Accepts an audio file and returns a voice embedding vector.

    Expected multipart/form-data:
      - audio: file (e.g. audio/webm from MediaRecorder)
    """
    import logging, traceback
    logger = logging.getLogger("eventib-voice")

    try:
        file_bytes = await audio.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Empty audio file")

        emb = _audio_to_embedding(file_bytes)
        return {"embedding": emb.tolist()}

    except HTTPException:
        # Let explicit HTTPExceptions bubble out with their status + detail
        raise

    except Exception as e:
        tb = traceback.format_exc()
        logger.error("Unexpected error in /embed: %s\n%s", e, tb)
        print("❌ Unexpected error in /embed:", e)
        print(tb)
        raise HTTPException(status_code=500, detail=f"Unexpected server error: {e}")




@app.post("/compare")
async def compare(
    audio: UploadFile = File(...),
    reference_embedding: str = Form(...),
    threshold: float = Form(0.80),
) -> dict:
    """
    Compare new audio against a reference embedding.

    Expected multipart/form-data:
      - audio: file (new recording)
      - reference_embedding: JSON-encoded list of floats
      - threshold: float (default 0.80)
    """
    file_bytes = await audio.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")

    # Parse reference embedding
    try:
        ref_list = json.loads(reference_embedding)
        ref_vec = np.array(ref_list, dtype="float32")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid reference_embedding JSON: {e}")

    probe_vec = _audio_to_embedding(file_bytes)
    sim = _cosine_similarity(probe_vec, ref_vec)
    is_match = sim >= float(threshold)

    return {
        "similarity": sim,
        "match": is_match,
        "threshold": float(threshold),
    }


if __name__ == "__main__":
    # Run with: python main.py
    uvicorn.run(app, host="127.0.0.1", port=8001)
