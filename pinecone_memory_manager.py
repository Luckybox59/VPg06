import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

# If best match score is below this value -> new memory.
# If best match score is >= this value -> update existing (duplicate/similar).
COSINE_SIMILARITY_THRESHOLD = 0.85


@dataclass(frozen=True)
class MemoryMatch:
    id: str
    score: float
    metadata: Dict[str, Any]


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PineconeMemoryManager:
    def __init__(
        self,
        *,
        openai_client: Any,
        embedding_model: str,
        index_name: str = "nemo",
        namespace_prefix: str = "chat",
        similarity_threshold: float = COSINE_SIMILARITY_THRESHOLD,
        top_k: int = 3,
    ) -> None:
        self._openai = openai_client
        self._embedding_model = embedding_model
        self._index_name = index_name
        self._namespace_prefix = namespace_prefix
        self._similarity_threshold = float(similarity_threshold)
        self._top_k = int(top_k)

        pinecone_api_key = os.getenv("PINECONE_API_KEY")
        if not pinecone_api_key:
            raise RuntimeError("Missing env var: PINECONE_API_KEY")

        self._index = self._init_index(pinecone_api_key)

    def _init_index(self, api_key: str) -> Any:
        try:
            from pinecone import Pinecone  # type: ignore

            pc = Pinecone(api_key=api_key)
            return pc.Index(self._index_name)
        except Exception:
            pass

        try:
            import pinecone  # type: ignore

            pinecone.init(api_key=api_key, environment=os.getenv("PINECONE_ENVIRONMENT"))
            return pinecone.Index(self._index_name)
        except Exception as e:
            raise RuntimeError(
                "Failed to init Pinecone client. Install `pinecone` and set PINECONE_API_KEY "
                "(and PINECONE_ENVIRONMENT if needed)."
            ) from e

    def _namespace(self, chat_id: int) -> str:
        return f"{self._namespace_prefix}:{chat_id}"

    def _embed(self, text: str) -> List[float]:
        text = (text or "").strip()
        if not text:
            raise ValueError("Cannot embed empty text")
        resp = self._openai.embeddings.create(model=self._embedding_model, input=text)
        return list(resp.data[0].embedding)

    def _query(self, vector: List[float], *, namespace: str, top_k: Optional[int] = None) -> List[MemoryMatch]:
        res = self._index.query(
            vector=vector,
            top_k=int(top_k) if top_k is not None else self._top_k,
            include_metadata=True,
            namespace=namespace,
        )

        matches: List[MemoryMatch] = []
        for m in getattr(res, "matches", []) or []:
            matches.append(
                MemoryMatch(
                    id=str(getattr(m, "id", "")),
                    score=float(getattr(m, "score", 0.0)),
                    metadata=dict(getattr(m, "metadata", {}) or {}),
                )
            )
        matches.sort(key=lambda x: x.score, reverse=True)
        return matches

    def upsert_message(
        self,
        *,
        chat_id: int,
        user_id: int,
        text: str,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str, float]:
        """
        Stores text into long-term memory using similarity gate.

        Returns: (action, vector_id, best_score)
          - action: "new" or "update"
        """
        namespace = self._namespace(chat_id)
        vector = self._embed(text)
        matches = self._query(vector, namespace=namespace)
        best = matches[0] if matches else None
        best_score = float(best.score) if best else 0.0

        now = _utc_iso()
        base_metadata: Dict[str, Any] = {
            "text": text,
            "chat_id": int(chat_id),
            "user_id": int(user_id),
            "created_at": now,
            "updated_at": now,
            "update_count": 0,
        }
        if extra_metadata:
            base_metadata.update(extra_metadata)

        if (best is None) or (best_score < self._similarity_threshold):
            vector_id = str(uuid.uuid4())
            self._index.upsert(
                vectors=[{"id": vector_id, "values": vector, "metadata": base_metadata}],
                namespace=namespace,
            )
            logger.info(
                "Pinecone memory NEW (ns={} id={} best_score={:.4f} threshold={:.4f})",
                namespace,
                vector_id,
                best_score,
                self._similarity_threshold,
            )
            return ("new", vector_id, best_score)

        vector_id = best.id
        previous_update_count = int(best.metadata.get("update_count", 0) or 0)
        merged_metadata = dict(best.metadata or {})
        merged_metadata.update(base_metadata)
        merged_metadata["created_at"] = best.metadata.get("created_at", now)
        merged_metadata["updated_at"] = now
        merged_metadata["update_count"] = previous_update_count + 1
        merged_metadata["last_score"] = best_score

        self._index.upsert(
            vectors=[{"id": vector_id, "values": vector, "metadata": merged_metadata}],
            namespace=namespace,
        )
        logger.info(
            "Pinecone memory UPDATE (ns={} id={} best_score={:.4f} threshold={:.4f} updates={})",
            namespace,
            vector_id,
            best_score,
            self._similarity_threshold,
            merged_metadata["update_count"],
        )
        return ("update", vector_id, best_score)

    def search(
        self,
        *,
        chat_id: int,
        query_text: str,
        top_k: Optional[int] = None,
        min_score: float = 0.0,
    ) -> List[MemoryMatch]:
        namespace = self._namespace(chat_id)
        vector = self._embed(query_text)
        matches = self._query(vector, namespace=namespace, top_k=top_k)
        return [m for m in matches if m.score >= float(min_score)]
