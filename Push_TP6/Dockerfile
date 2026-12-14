FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends git libsndfile1 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir transformers==4.57.6 peft==0.18.0 accelerate safetensors sentencepiece omegaconf einx einops librosa soundfile "numpy<2" soxr fastapi uvicorn loguru tqdm
RUN git clone https://github.com/SparkAudio/Spark-TTS /spark && git -C /spark checkout 2f1ea9082400547242641f5271b6f941c9f439d1
ENV PYTHONPATH=/spark HF_HOME=/cache/hf PYTHONUNBUFFERED=1
WORKDIR /app
COPY *.py index.html ./
RUN python -c "from sparktts.models.audio_tokenizer import BiCodecTokenizer; import peft"
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
