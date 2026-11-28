FROM python:3.12-slim-bookworm
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends git libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/see-through
RUN git init -q && git remote add origin https://github.com/shitagaki-lab/see-through.git && git fetch --depth=1 origin df019de5129d6c4b406587a14c3501669441a783 && git checkout --detach FETCH_HEAD && ln -s common/assets assets
COPY requirements.txt /tmp/service-requirements.txt
RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 && pip install -r /tmp/service-requirements.txt
ENV PYTHONPATH=/opt/see-through/common:/opt/see-through HF_HOME=/opt/hf-cache TORCH_HOME=/opt/torch-cache
RUN hf download layerdifforg/seethroughv0.0.2_layerdiff3d --revision 4477e6ce529bc6a141732e1a55a4932176db3b89 --local-dir /opt/weights/layerdiff && hf download layerdifforg/seethroughv0.0.1_marigold --revision 4f4ffc46050b6feb764b628859968a26e76e6b6a --local-dir /opt/weights/depth
RUN hf download dreMaz/AnimeMangaInpainting lama_large_512px.ckpt --revision ff1a30bac3d13d942ebac7532ccecfba784207a3 --local-dir /opt/torch-cache/hub/checkpoints && echo "11d30fbb3000fb2eceae318b75d9ced9229d99ae990a7f8b3ac35c8d31f2c935  /opt/torch-cache/hub/checkpoints/lama_large_512px.ckpt" | sha256sum -c -
RUN python inference/scripts/inference_psd.py --help > /dev/null
RUN useradd -m -u 1000 worker && mkdir -p /home/worker/jobs && chown worker:worker /home/worker/jobs
WORKDIR /home/worker
COPY app.py /home/worker/app.py
ENV HOME=/home/worker HF_HUB_OFFLINE=1
USER worker
EXPOSE 7860
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","7860","--workers","1"]
