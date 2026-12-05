"""Local E5 inference. Heavy dependencies are loaded on first use."""

import re
from threading import Lock
from dataclasses import dataclass

import numpy as np

from app.core.config import settings


DIMENSIONS = 768
DEFAULT_REVISION = "d13f1b27baf31030b7fd040960d60d909913633f"
ENCODER_VERSION = "e5-masked-mean-l2-v1"
NORM_TOLERANCE = 1e-5
PREFIX = re.compile(r"^(?:(?:passage|query):\s*)+", re.IGNORECASE)


class EmbeddingError(RuntimeError):
    pass


class InvalidVectorError(EmbeddingError):
    pass


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str = settings.embedding_model
    revision: str = DEFAULT_REVISION
    device: str = "auto"
    batch_size: int = 8
    cache_dir: str | None = None
    max_tokens: int = 512
    local_files_only: bool = False

    def __post_init__(self):
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", self.model_name):
            raise ValueError("Model must be a Hugging Face repository ID.")
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Model revision must be a full 40-character Git commit SHA.")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("Device must be auto, cpu or cuda.")
        if self.batch_size < 1 or not 1 <= self.max_tokens <= 512:
            raise ValueError("Batch size must be positive and token limit must be between 1 and 512.")
        if settings.embedding_dimension != DIMENSIONS:
            raise ValueError("The existing pgvector schema requires 768 dimensions.")


def e5_text(content, kind):
    if not isinstance(content, str):
        raise EmbeddingError("Embedding input must be text.")
    content = PREFIX.sub("", content.strip()).strip()
    if not content:
        raise EmbeddingError("Embedding input is empty.")
    return f"{kind}: {content}"


def validate_vectors(values, count):
    try:
        vectors = np.asarray(values)
        if vectors.dtype.kind not in "fiu":
            raise InvalidVectorError("Embedding output must contain real numeric values.")
        with np.errstate(over="ignore", invalid="ignore"):
            vectors = vectors.astype(np.float32, copy=False)
    except (ValueError, TypeError, OverflowError) as error:
        raise InvalidVectorError("Embedding output is not numeric.") from error
    if vectors.shape != (count, DIMENSIONS) or not np.isfinite(vectors).all():
        raise InvalidVectorError(f"Expected {count} finite embedding vectors of {DIMENSIONS} dimensions.")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    if not np.allclose(norms, 1.0, atol=NORM_TOLERANCE, rtol=0):
        raise InvalidVectorError("Embedding vectors must have a nonzero unit L2 norm.")
    return vectors


def select_device(torch, requested):
    if requested == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if requested == "cuda":
        raise EmbeddingError("CUDA was requested but PyTorch cannot access a compatible device.")
    return "cpu"


class LocalE5:
    def __init__(self, config=None):
        self.config = config or EmbeddingConfig()
        self.device = None
        self.revision = self.config.revision
        self.model_name = self.config.model_name
        self.runtime = None
        self.max_tokens = None
        self._initialization_lock = Lock()

    def initialize(self):
        with self._initialization_lock:
            self._initialize()

    def _initialize(self):
        if self.runtime is not None:
            return
        try:
            import torch
            import transformers
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise EmbeddingError("Local model dependencies are unavailable. Install CUDA-enabled "
                                 "PyTorch where supported and requirements-embeddings.txt.") from error

        options = {
            "revision": self.revision, "cache_dir": self.config.cache_dir,
            "local_files_only": self.config.local_files_only, "trust_remote_code": False,
        }
        device = select_device(torch, self.config.device)
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True, **options)
            model = AutoModel.from_pretrained(self.model_name, use_safetensors=True, **options)
            if model.config.hidden_size != DIMENSIONS:
                raise EmbeddingError("Model hidden size is incompatible with VECTOR(768).")
            resolved = getattr(model.config, "_commit_hash", None)
            if resolved and resolved != self.revision:
                raise EmbeddingError("Loaded model revision differs from the requested commit.")
            limit = model.config.max_position_embeddings
            if model.config.model_type == "xlm-roberta":
                limit -= model.config.pad_token_id + 1
            model = model.to(device).eval()
        except EmbeddingError:
            raise
        except Exception as error:
            raise EmbeddingError(f"Could not load pinned model {self.model_name}@{self.revision} "
                                 f"on {device} ({type(error).__name__}). Check cache, network and runtime.") from error
        self._torch, self._tokenizer, self._model = torch, tokenizer, model
        self.max_tokens = min(self.config.max_tokens, tokenizer.model_max_length, limit)
        self.device = device
        self.runtime = {
            "torch": str(torch.__version__), "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        }

    def unload(self):
        """Release the cached model after an explicitly sequential voice turn."""
        with self._initialization_lock:
            if self.runtime is None:
                return
            torch, device = self._torch, self.device
            del self._model, self._tokenizer, self._torch
            self.runtime = self.device = self.max_tokens = None
            if device == "cuda":
                torch.cuda.empty_cache()

    def token_count(self, content, kind="passage"):
        prepared = e5_text(content, kind)
        self.initialize()
        ids = self._tokenizer(prepared, add_special_tokens=True, truncation=False, verbose=False)
        return len(ids["input_ids"])

    def _embed(self, texts, kind):
        if isinstance(texts, str):
            raise EmbeddingError("Batch input must be a sequence of text documents.")
        prepared = [e5_text(item, kind) for item in texts]
        if not prepared:
            raise EmbeddingError("Embedding batch is empty.")
        self.initialize()
        batches = []
        for start in range(0, len(prepared), self.config.batch_size):
            batch = prepared[start:start + self.config.batch_size]
            inputs = self._tokenizer(batch, padding=True, truncation=False, verbose=False,
                                     return_tensors="pt")
            if inputs["input_ids"].shape[1] > self.max_tokens:
                raise EmbeddingError(f"Input exceeds {self.max_tokens} tokens. Split it before embedding.")
            try:
                inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}
                with self._torch.inference_mode():
                    hidden = self._model(**inputs).last_hidden_state.float()
                    mask = inputs["attention_mask"].unsqueeze(-1).bool()
                    pooled = hidden.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)
                    vectors = self._torch.nn.functional.normalize(pooled, p=2, dim=1)
                    batches.append(validate_vectors(vectors.cpu().numpy(), len(batch)))
            except EmbeddingError:
                raise
            except Exception as error:
                raise EmbeddingError(f"Embedding inference failed on {self.device} "
                                     f"({type(error).__name__}).") from error
        return np.concatenate(batches)

    def embed_documents(self, texts):
        return self._embed(texts, "passage")

    def embed_queries(self, texts):
        return self._embed(texts, "query")

    def embed_document(self, content):
        return self.embed_documents([content])[0]

    def embed_query(self, content):
        return self.embed_queries([content])[0]


