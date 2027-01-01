"""
Modal.com serverless GPU endpoint for Jeal music isolation (vocals only).

Uses BS-Roformer (model_bs_roformer_ep_317_sdr_12.9755.ckpt) on a T4 GPU,
accepting compact audio extracted on the phone and returning isolated vocals
as AAC .m4a.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import modal
from fastapi import File, Header, HTTPException, UploadFile
from fastapi.responses import Response

MODEL_FILENAME = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
MODEL_DIR = "/models"

app = modal.App("jeal-music-isolation")
model_volume = modal.Volume.from_name("jeal-vocals-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("audio-separator[gpu]", "fastapi[standard]", "python-multipart")
)


@app.cls(
    image=image,
    gpu="T4",
    scaledown_window=180,
    timeout=300,
    volumes={MODEL_DIR: model_volume},
)
class VocalIsolator:
    @modal.enter()
    def load_model(self):
        from audio_separator.separator import Separator

        model_path = Path(MODEL_DIR) / MODEL_FILENAME
        existed = model_path.exists()

        self.separator = Separator(
            model_file_dir=MODEL_DIR,
            output_dir="/tmp/jeal_out",
            output_single_stem="Vocals",
            output_format="WAV",
        )
        self.separator.load_model(model_filename=MODEL_FILENAME)

        if not existed:
            model_volume.commit()

    @modal.fastapi_endpoint(method="POST")
    async def isolate(
        self,
        audio: UploadFile = File(...),
        x_jeal_key: str | None = Header(default=None),
    ):
        expected_key = os.environ.get("JEAL_API_KEY")
        if expected_key and x_jeal_key != expected_key:
            raise HTTPException(status_code=401, detail="Invalid API key")

        tmpdir = tempfile.mkdtemp(prefix="jeal_")
        try:
            suffix = Path(audio.filename or "audio.m4a").suffix or ".m4a"
            in_path = os.path.join(tmpdir, f"input{suffix}")
            out_dir = os.path.join(tmpdir, "out")
            os.makedirs(out_dir, exist_ok=True)

            data = await audio.read()
            if not data:
                raise HTTPException(status_code=400, detail="Empty audio upload")
            with open(in_path, "wb") as f:
                f.write(data)

            self.separator.output_dir = out_dir
            output_files = self.separator.separate(in_path)
            if not output_files:
                raise HTTPException(status_code=500, detail="Separator produced no output")

            vocals_path = output_files[0]
            if not os.path.isabs(vocals_path):
                vocals_path = os.path.join(out_dir, vocals_path)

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
            shutil.rmtree(tmpdir, ignore_errors=True)
