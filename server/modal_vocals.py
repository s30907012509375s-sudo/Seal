"""
Modal.com serverless endpoint for Jeal music isolation (vocals only).

Runs directly on onnxruntime + numpy (no audio-separator / PyTorch / librosa
overhead) on Modal's free no-card CPU tier (8 cores, 4 GB RAM) using
UVR-MDX-NET-Voc_FT.onnx with exact TRvlvr STFT/iSTFT parameters.

If you attach a payment method to enable GPUs later, you can add gpu="T4"
and include "onnxruntime-gpu" with CUDAExecutionProvider.
"""

import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import modal

MODEL_FILENAME = "UVR-MDX-NET-Voc_FT.onnx"
MODEL_URL = (
    f"https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/{MODEL_FILENAME}"
)
MODEL_DIR = "/models"
MIN_MODEL_BYTES = 60_000_000

# MDX-Net parameters verified against TRvlvr model_data.json
# (UVR-MDX-NET-Voc_FT tail MD5: 77d07b2667ddf05b9e3175941b4454a0).
# Note: sherpa-onnx embedded metadata mistakenly writes n_fft=6144;
# the model was trained with n_fft=7680.
SAMPLE_RATE = 44100
N_FFT = 7680
HALF_FFT = N_FFT // 2  # 3840
HOP = 1024
DIM_F = 3072
DIM_T = 256
CHUNK = HOP * (DIM_T - 1)  # 261120 samples (~5.92s)
OVERLAP = 8192  # ~0.186s, > N_FFT for clean cross-fade
STEP = CHUNK - OVERLAP  # 252928 samples
COMPENSATE = 1.021

app = modal.App("jeal-music-isolation")
model_volume = modal.Volume.from_name("jeal-vocals-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("onnxruntime", "numpy", "fastapi[standard]", "python-multipart")
)


def _ensure_model(model_path: Path) -> bool:
    """Download model if absent or truncated. Returns True if newly downloaded."""
    if model_path.exists() and model_path.stat().st_size >= MIN_MODEL_BYTES:
        return False
    model_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = model_path.with_suffix(model_path.suffix + ".part")
    print(f"[jeal] Downloading {MODEL_FILENAME} from {MODEL_URL}...")
    urllib.request.urlretrieve(MODEL_URL, part_path)
    size = part_path.stat().st_size
    if size < MIN_MODEL_BYTES:
        raise RuntimeError(f"Downloaded model too small: {size} bytes")
    part_path.replace(model_path)
    print(f"[jeal] Saved {MODEL_FILENAME} ({size:,} bytes)")
    return True


@app.cls(
    image=image,
    cpu=8.0,
    memory=4096,
    scaledown_window=180,
    timeout=300,
    volumes={MODEL_DIR: model_volume},
    secrets=[modal.Secret.from_name("jeal-secret")],
)
class VocalIsolator:
    @modal.enter()
    def load_model(self):
        import numpy as np
        import onnxruntime as ort

        os.environ["OMP_NUM_THREADS"] = "8"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"

        model_path = Path(MODEL_DIR) / MODEL_FILENAME
        downloaded = _ensure_model(model_path)
        if downloaded:
            model_volume.commit()

        # Precompute periodic Hann window and overlap-add normalization envelope.
        self.window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
        env = np.zeros(CHUNK + N_FFT, dtype=np.float32)
        w2 = self.window * self.window
        for t in range(DIM_T):
            start = t * HOP
            env[start : start + N_FFT] += w2
        ola_env = env[HALF_FFT : HALF_FFT + CHUNK]
        self.ola_env = np.where(ola_env > 1e-10, ola_env, 1.0).astype(np.float32)

        # Configure ONNX Runtime for max CPU throughput on 8 cores.
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 8
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

        # Warm up arena allocator & thread pool once on container start.
        t0 = time.perf_counter()
        dummy = np.zeros((1, 4, DIM_F, DIM_T), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})
        print(
            f"[jeal] Model ready ({model_path.stat().st_size:,} bytes), "
            f"warmup={time.perf_counter() - t0:.2f}s"
        )

    def _separate_pcm(self, pcm: "np.ndarray") -> tuple["np.ndarray", dict]:
        """Separate stereo float32 PCM shaped (2, N) into vocals (2, N)."""
        import numpy as np
        from numpy.lib.stride_tricks import sliding_window_view

        total_samples = pcm.shape[1]
        out_chunks: list[np.ndarray] = []
        carry: np.ndarray | None = None
        x = np.empty((1, 4, DIM_F, DIM_T), dtype=np.float32)
        out_spec = np.empty((2, DIM_T, HALF_FFT + 1), dtype=np.complex64)
        fade_in = np.linspace(0.0, 1.0, OVERLAP, endpoint=False, dtype=np.float32)
        fade_out = 1.0 - fade_in

        t_stft = 0.0
        t_onnx = 0.0
        t_istft = 0.0
        chunks = 0

        pos = 0
        first = True
        while pos < total_samples:
            chunks += 1
            is_last = pos + CHUNK >= total_samples

            end = min(pos + CHUNK, total_samples)
            seg_len = end - pos
            if seg_len == CHUNK:
                segment = pcm[:, pos:end]
            else:
                segment = np.zeros((2, CHUNK), dtype=np.float32)
                segment[:, :seg_len] = pcm[:, pos:end]

            # --- STFT ---
            t0 = time.perf_counter()
            is_mono = bool(np.array_equal(segment[0], segment[1]))
            if is_mono:
                padded = np.pad(segment[0], (HALF_FFT, HALF_FFT), mode="reflect")
                frames = sliding_window_view(padded, N_FFT)[::HOP]  # (DIM_T, N_FFT)
                spec = np.fft.rfft(frames * self.window, axis=-1)[:, :DIM_F]
                spec[:, :3] = 0
                re_t = spec.real.T
                im_t = spec.imag.T
                x[0, 0] = re_t
                x[0, 1] = im_t
                x[0, 2] = re_t
                x[0, 3] = im_t
            else:
                padded = np.pad(segment, ((0, 0), (HALF_FFT, HALF_FFT)), mode="reflect")
                frames = sliding_window_view(padded, N_FFT, axis=1)[:, ::HOP, :]  # (2, DIM_T, N_FFT)
                spec = np.fft.rfft(frames * self.window, axis=-1)[..., :DIM_F]
                spec[..., :3] = 0
                x[0, 0] = spec[0].real.T
                x[0, 1] = spec[0].imag.T
                x[0, 2] = spec[1].real.T
                x[0, 3] = spec[1].imag.T
            t_stft += time.perf_counter() - t0

            # --- ONNX inference ---
            t0 = time.perf_counter()
            pred = self.session.run(None, {self.input_name: x})[0][0] * COMPENSATE
            t_onnx += time.perf_counter() - t0

            # --- iSTFT + overlap-add ---
            t0 = time.perf_counter()
            out_spec.fill(0)
            out_spec[0, :, :DIM_F] = (pred[0] + 1j * pred[1]).T
            out_spec[1, :, :DIM_F] = (pred[2] + 1j * pred[3]).T
            istft_frames = np.fft.irfft(out_spec, n=N_FFT, axis=-1).astype(np.float32) * self.window

            acc = np.zeros((2, CHUNK + N_FFT), dtype=np.float32)
            for t in range(DIM_T):
                start = t * HOP
                acc[:, start : start + N_FFT] += istft_frames[:, t, :]
            vocals = acc[:, HALF_FFT : HALF_FFT + CHUNK] / self.ola_env
            t_istft += time.perf_counter() - t0

            # Cross-fade chunk boundaries.
            if not is_last:
                vocals[:, CHUNK - OVERLAP :] *= fade_out
            if not first and carry is not None:
                vocals[:, :OVERLAP] = vocals[:, :OVERLAP] * fade_in + carry

            if is_last:
                emit = min(CHUNK, total_samples - pos)
                out_chunks.append(vocals[:, :emit].copy())
                break

            emit = min(STEP, total_samples - pos)
            out_chunks.append(vocals[:, :emit].copy())
            carry = vocals[:, STEP:].copy()
            first = False
            pos += STEP

        stats = {
            "chunks": chunks,
            "stft_ms": round(t_stft * 1000),
            "onnx_ms": round(t_onnx * 1000),
            "istft_ms": round(t_istft * 1000),
        }
        return np.concatenate(out_chunks, axis=1), stats

    @modal.asgi_app()
    def web_app(self):
        import numpy as np
        from fastapi import FastAPI, File, Header, HTTPException, UploadFile
        from fastapi.responses import Response

        web = FastAPI()

        @web.get("/")
        async def health():
            return {
                "status": "ok",
                "model": MODEL_FILENAME,
                "engine": "onnxruntime-direct",
            }

        @web.post("/")
        async def isolate(
            audio: UploadFile = File(...),
            x_jeal_key: str | None = Header(default=None),
        ):
            expected_key = os.environ.get("JEAL_API_KEY")
            if expected_key and x_jeal_key != expected_key:
                raise HTTPException(status_code=401, detail="Invalid API key")

            t_total_start = time.perf_counter()
            tmpdir = tempfile.mkdtemp(prefix="jeal_")
            try:
                suffix = Path(audio.filename or "audio.m4a").suffix or ".m4a"
                in_path = os.path.join(tmpdir, f"input{suffix}")
                m4a_path = os.path.join(tmpdir, "vocals.m4a")

                data = await audio.read()
                if not data:
                    raise HTTPException(status_code=400, detail="Empty audio upload")
                with open(in_path, "wb") as f:
                    f.write(data)

                # Decode input audio to stereo 44.1kHz float32 PCM over pipe.
                t0 = time.perf_counter()
                dec = subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-i",
                        in_path,
                        "-vn",
                        "-ac",
                        "2",
                        "-ar",
                        str(SAMPLE_RATE),
                        "-f",
                        "f32le",
                        "pipe:1",
                    ],
                    capture_output=True,
                )
                if dec.returncode != 0 or not dec.stdout:
                    err = dec.stderr.decode("utf-8", errors="replace")[-500:]
                    raise HTTPException(
                        status_code=500, detail=f"FFmpeg decode failed: {err}"
                    )
                n_frames = len(dec.stdout) // (2 * 4)
                if n_frames == 0:
                    raise HTTPException(status_code=400, detail="No audio samples decoded")
                pcm = np.frombuffer(dec.stdout, dtype=np.float32)[: n_frames * 2].reshape(
                    n_frames, 2
                ).T
                dec_ms = round((time.perf_counter() - t0) * 1000)

                # Run direct onnxruntime + numpy MDX-Net separation.
                vocals, stats = self._separate_pcm(pcm)

                # Encode separated vocals directly from stdin pipe to AAC .m4a.
                t0 = time.perf_counter()
                interleaved = np.clip(vocals.T, -1.0, 1.0).astype(np.float32, copy=False)
                enc = subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "f32le",
                        "-ar",
                        str(SAMPLE_RATE),
                        "-ac",
                        "2",
                        "-i",
                        "pipe:0",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-movflags",
                        "+faststart",
                        m4a_path,
                    ],
                    input=np.ascontiguousarray(interleaved).tobytes(),
                    capture_output=True,
                )
                if enc.returncode != 0 or not os.path.exists(m4a_path):
                    err = enc.stderr.decode("utf-8", errors="replace")[-500:]
                    raise HTTPException(
                        status_code=500, detail=f"FFmpeg encode failed: {err}"
                    )
                with open(m4a_path, "rb") as f:
                    m4a_bytes = f.read()
                enc_ms = round((time.perf_counter() - t0) * 1000)
                total_ms = round((time.perf_counter() - t_total_start) * 1000)

                print(
                    f"[jeal] dur={n_frames / SAMPLE_RATE:.2f}s chunks={stats['chunks']} "
                    f"dec={dec_ms}ms stft={stats['stft_ms']}ms onnx={stats['onnx_ms']}ms "
                    f"istft={stats['istft_ms']}ms enc={enc_ms}ms total={total_ms}ms "
                    f"out={len(m4a_bytes)}B"
                )
                return Response(
                    content=m4a_bytes,
                    media_type="audio/mp4",
                    headers={
                        "X-Jeal-Process-Ms": str(total_ms),
                        "X-Jeal-Onnx-Ms": str(stats["onnx_ms"]),
                        "X-Jeal-Chunks": str(stats["chunks"]),
                    },
                )
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)

        return web
