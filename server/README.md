# Jeal Music Isolation GPU Server (Modal.com)

Serverless GPU endpoint using **BS-Roformer** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`) on a Modal T4 GPU.
The Jeal app extracts audio locally (tiny `.m4a`), uploads only the audio, receives isolated vocals (`.m4a`), and muxes it back with the video on your phone.

## Setup & Deploy

1. Install Modal CLI:
   ```bash
   pip install modal
   ```
2. Log in to Modal:
   ```bash
   modal setup
   ```
3. (Optional) Protect the endpoint with an API key:
   ```bash
   modal secret create jeal-secret JEAL_API_KEY="YOUR_STRONG_SECRET"
   ```
   Then attach `secrets=[modal.Secret.from_name("jeal-secret")]` to `@app.cls(...)` in `server/modal_vocals.py`.
4. Deploy:
   ```bash
   modal deploy server/modal_vocals.py
   ```
5. Copy the printed `https://...modal.run` endpoint URL and paste it inside Jeal:
   - **Settings → General → Music isolation server** (or tap the **Music isolation (Server)** chip before downloading).
