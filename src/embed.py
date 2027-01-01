"""Local text embeddings: multilingual-e5-small on CPU (0.47 GB, downloaded once)."""
import hashlib
import json
import threading

import numpy as np

from src import config
from src.common import read_saved, write_text

_model = None
saved_dir = None  # set by `eval`: vectors found here are used instead of running the model
_lock = threading.Lock()


def _embed(texts):
    """Vectors rounded to 6 digits, so saved and new ones are the same."""
    if saved_dir is None:
        return np.round(_run_model(texts), 6)
    name = hashlib.sha256(json.dumps([config.EMBED_MODEL, texts], ensure_ascii=False).encode("utf-8")).hexdigest()[:32]
    path = saved_dir / "embed" / f"{name}.json"
    vectors = read_saved(path)
    if vectors is None:
        vectors = [[round(float(x), 6) for x in v] for v in _run_model(texts)]
        write_text(path, json.dumps(vectors))
    return np.array(vectors, dtype=np.float32)


def _run_model(texts):
    global _model
    with _lock:
        if _model is None:
            # Imported here because it is slow and `extract` does not need it.
            from fastembed import TextEmbedding
            from fastembed.common.model_description import ModelSource, PoolingType

            TextEmbedding.add_custom_model(
                model=config.EMBED_MODEL, pooling=PoolingType.MEAN, normalization=True,
                sources=ModelSource(hf=config.EMBED_MODEL), dim=384, model_file="onnx/model.onnx",
            )
            _model = TextEmbedding(config.EMBED_MODEL, cache_dir=str(config.MODEL_CACHE))
        return np.array(list(_model.embed(texts)), dtype=np.float32)


# E5 models are trained with these two prefixes.
def embed_passages(texts):
    return _embed([f"passage: {t}" for t in texts])


def embed_query(text):
    return _embed([f"query: {text}"])[0]
