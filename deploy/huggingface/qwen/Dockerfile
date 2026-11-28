FROM python:3.12-slim-bookworm
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/comfy
RUN git init -q && git remote add origin https://github.com/Comfy-Org/ComfyUI.git && git fetch --depth=1 origin 8f04fd6ecf4a548937971e840af2a985529fab76 && git checkout --detach FETCH_HEAD
RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 && pip install -r requirements.txt transformers==5.20.1 "huggingface_hub>=1.31,<3"
RUN hf download Comfy-Org/Qwen-Image-2.1 diffusion_models/qwen_image_2.1_int8_convrot.safetensors text_encoders/qwen3vl_8b_w4a8.safetensors vae/qwen_image_2.1_vae_bf16.safetensors --revision aacf31a6d48e707f352ecba714cee0680da3479b --local-dir /opt/comfy/models
COPY weights.sha256 /opt/comfy/weights.sha256
RUN cd /opt/comfy/models && sha256sum -c /opt/comfy/weights.sha256
RUN useradd -m -u 1000 worker && mkdir -p /home/worker/input /home/worker/output /home/worker/temp /home/worker/user && chown -R worker:worker /home/worker
ENV HOME=/home/worker HF_HUB_OFFLINE=1
USER worker
EXPOSE 7860
CMD ["python","main.py","--listen","0.0.0.0","--port","7860","--disable-all-custom-nodes","--disable-auto-launch","--disable-assets","--offline","--input-directory","/home/worker/input","--output-directory","/home/worker/output","--temp-directory","/home/worker/temp","--user-directory","/home/worker/user"]
