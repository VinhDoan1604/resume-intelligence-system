FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MODEL_CACHE=/models
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Put the embedding model in the image, so running it needs only the LLM API.
COPY src/__init__.py src/config.py src/common.py src/embed.py src/
RUN python -c "from src import embed; embed.embed_query('test')"
ENV HF_HUB_OFFLINE=1

COPY . .
CMD ["python", "run.py", "--help"]
