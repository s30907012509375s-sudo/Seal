"""
Modal.com serverless endpoint for Jeal music isolation (vocals only).

Runs on Modal's free no-card CPU tier (8 cores, 8 GB RAM) with
UVR-MDX-NET-Voc_FT.onnx. If you attach a payment method to enable GPUs,
set gpu="T4" and switch MODEL_FILENAME to:
"model_bs_roformer_ep_317_sdr_12.9755.ckpt"
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import modal

MODEL_FILENAME = "UVR-MDX-NET-Voc_FT.onnx"
MODEL_DIR = "/models"
DEFAULT_OUT_DIR = "/tmp/jeal_out"

app = modal.App("jeal-music-isolation")
model_volume = modal.Volume.from_name("jeal-vocals-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("audio-separator[gpu]", "fastapi[standard]", "python-multipart")
)


@app.cls(
    image=image,
    cpu=8.0,
    memory=8192,
    scaledown_window=180,
    timeout=300,
    volumes={MODEL_DIR: model_volume},
    secrets=[modal.Secret.from_name("jeal-secret")],
)
class VocalIsolator:
    @modal.enter()
    def load_model(self):
        import torch
        from audio_separator.separator import Separator

        os.environ["OMP_NUM_THREADS"] = "8"
        torch.set_num_threads(8)
        os.makedirs(DEFAULT_OUT_DIR, exist_ok=True)

        model_path = Path(MODEL_DIR) / MODEL_FILENAME
        existed = model_path.exists()

        self.separator = Separator(
            model_file_dir=MODEL_DIR,
            output_dir=DEFAULT_OUT_DIR,
            output_single_stem="Vocals",
            output_format="WAV",
        )
        self.separator.load_model(model_filename=MODEL_FILENAME)

        if not existed:
            model_volume.commit()

    @modal.asgi_app()
    def web_app(self):
        from fastapi import FastAPI, File, Header, HTTPException, UploadFile
        from fastapi.responses import Response

        web = FastAPI()
        separator = self.separator

        @web.get("/")
        async def health():
            return {"status": "ok", "model": MODEL_FILENAME}

        @web.post("/")
        async def isolate(
            audio: UploadFile = File(...),
            x_jeal_key: str | None = Header(default=None),
        ):
            expected_key = os.environ.get("JEAL_API_KEY")
            if expected_key and x_jeal_key != expected_key:
                raise HTTPException(status_code=401, detail="Invalid API key")

            tmpdir = tempfile.mkdtemp(prefix="jeal_")
            cleanup_extra: list[str] = []
            try:
                suffix = Path(audio.filename or "audio.m4a").suffix or ".m4a"
                in_path = os.path.join(tmpdir, f"input{suffix}")
                wav_path = os.path.join(tmpdir, "input.wav")
                out_dir = os.path.join(tmpdir, "out")
                os.makedirs(out_dir, exist_ok=True)

                data = await audio.read()
                if not data:
                    raise HTTPException(status_code=400, detail="Empty audio upload")
                with open(in_path, "wb") as f:
                    f.write(data)

                dec = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        in_path,
                        "-vn",
                        "-ac",
                        "2",
                        "-ar",
                        "44100",
                        "-c:a",
                        "pcm_s16le",
                        wav_path,
                    ],
                    capture_output=True,
                    text=True,
                )
                if dec.returncode != 0 or not os.path.exists(wav_path):
                    raise HTTPException(
                        status_code=500,
                        detail=f"FFmpeg decode failed: {dec.stderr[-500:]}",
                    )

                separator.output_dir = out_dir
                if getattr(separator, "model_instance", None) is not None:
                    separator.model_instance.output_dir = out_dir

                output_files = separator.separate(wav_path)
                if not output_files:
                    raise HTTPException(
                        status_code=500, detail="Separator produced no output"
                    )

                raw_vocals = output_files[0]
                candidates = [
                    raw_vocals if os.path.isabs(raw_vocals) else os.path.join(out_dir, raw_vocals),
                    os.path.join(DEFAULT_OUT_DIR, os.path.basename(raw_vocals)),
                ]
                vocals_path = next((p for p in candidates if os.path.exists(p)), None)
                if vocals_path is None:
                    raise HTTPException(
                        status_code=500,
                        detail=f"Output file not found: {raw_vocals}",
                    )
                if vocals_path.startswith(DEFAULT_OUT_DIR):
                    cleanup_extra.append(vocals_path)

                m4a_path = os.path.join(tmpdir, "vocals.m4a")
                proc = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        vocals_path,
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-ar",
                        "44100",
                        "-ac",
                        "2",
                        m4a_path,
                    ],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0 or not os.path.exists(m4a_path):
                    raise HTTPException(
                        status_code=500,
                        detail=f"FFmpeg encode failed: {proc.stderr[-500:]}",
                    )

                with open(m4a_path, "rb") as f:
                    m4a_bytes = f.read()

                return Response(content=m4a_bytes, media_type="audio/mp4")
            finally:
                for p in cleanup_extra:
                    try:
                        os.remove(p)
                    except OSError:
                        pass
                shutil.rmtree(tmpdir, ignore_errors=True)

        return web
