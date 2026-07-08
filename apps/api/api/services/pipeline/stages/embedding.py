"""Stage 5 — Milvus embedding → 'segments' collection.

Dense  : configurable-dimension embedder (default: text-embedding-3-small 1024-d COSINE)
Sparse : BM25 — computed natively by Milvus server-side (no FastEmbed needed)
Fusion : RRFRanker — handled at query time via MilvusClient.hybrid_search()
"""

import asyncio
import logging

from openvideosearch_core.backends.embedder import EmbedderBackend
from openvideosearch_core.models.segment import Segment
from pymilvus import DataType, Function, FunctionType, MilvusClient

logger = logging.getLogger(__name__)

SEGMENTS_COLLECTION = "segments"


def _existing_dense_dim(client: MilvusClient) -> int | None:
    """Return the dense_vector dimension of the existing collection, or None if absent."""
    if SEGMENTS_COLLECTION not in set(client.list_collections()):
        return None
    info = client.describe_collection(SEGMENTS_COLLECTION)
    for field in info.get("fields", []):
        if field.get("name") == "dense_vector":
            return field.get("params", {}).get("dim")
    return None


def _ensure_collection(client: MilvusClient, dim: int) -> None:
    """Create the 'segments' collection if it does not already exist.

    Raises RuntimeError when the collection exists with a different dense_vector
    dimension — this means the embedder was changed and a reindex is required.

    Schema
    ──────
    id            VARCHAR  primary key
    media_id      VARCHAR  indexed
    media_kind    VARCHAR  indexed  (video | audio | image)
    start_sec     FLOAT
    end_sec       FLOAT
    segment_index INT64
    content       VARCHAR  BM25-analyzed  → sparse_vector auto-generated
    sparse_vector SPARSE_FLOAT_VECTOR   (server-side BM25)
    dense_vector  FLOAT_VECTOR(dim)     (configurable — matches embedder.dimension)
    extra         JSON                  {frame_keys}
    """
    existing_dim = _existing_dense_dim(client)
    if existing_dim is not None:
        if existing_dim != dim:
            raise RuntimeError(
                f"Milvus '{SEGMENTS_COLLECTION}' collection has dense_vector dim={existing_dim} "
                f"but embedder reports dim={dim}. "
                "Drop/rebuild the collection or reindex all videos before continuing: "
                f"milvus.drop_collection('{SEGMENTS_COLLECTION}')"
            )
        return  # collection exists with correct dim

    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("media_id", DataType.VARCHAR, max_length=64)
    schema.add_field("media_kind", DataType.VARCHAR, max_length=16)
    schema.add_field("start_sec", DataType.FLOAT)
    schema.add_field("end_sec", DataType.FLOAT)
    schema.add_field("segment_index", DataType.INT64)
    schema.add_field(
        "content",
        DataType.VARCHAR,
        max_length=65_535,
        enable_analyzer=True,
        analyzer_params={"type": "standard"},
        enable_match=True,
    )
    # sparse_vector is AUTO-populated by the BM25 function below — do NOT insert it manually.
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=dim)
    schema.add_field("extra", DataType.JSON)

    schema.add_function(
        Function(
            name="bm25",
            function_type=FunctionType.BM25,
            input_field_names=["content"],
            output_field_names="sparse_vector",
        )
    )

    index_params = MilvusClient.prepare_index_params()
    index_params.add_index(
        field_name="dense_vector",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200},
    )
    index_params.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
    )
    index_params.add_index(field_name="media_id", index_type="Trie")
    index_params.add_index(field_name="media_kind", index_type="Trie")

    client.create_collection(
        collection_name=SEGMENTS_COLLECTION,
        schema=schema,
        index_params=index_params,
    )
    logger.info(
        "Created Milvus collection '%s' (dense=%d-d COSINE + BM25 sparse)",
        SEGMENTS_COLLECTION,
        dim,
    )


async def run_embedding_stage(
    media_id: str,
    kind: str,
    segments: list[Segment],
    embedder: EmbedderBackend,
    milvus: MilvusClient,
) -> list[Segment]:
    """Stage 5: embed segments and upsert to Milvus 'segments' collection.

    Dense vectors are computed client-side via the configured embedder.
    BM25 sparse vectors are generated server-side by Milvus — no FastEmbed needed.
    """
    if not segments:
        return segments

    await asyncio.to_thread(_ensure_collection, milvus, embedder.dimension)

    texts = [s.search_text or s.transcript_text or "" for s in segments]
    dense_vecs = await embedder.embed_documents(texts)

    rows = []
    for i, seg in enumerate(segments):
        rows.append(
            {
                "id": str(seg.id),
                "media_id": str(media_id),
                "media_kind": kind,
                "start_sec": seg.start_sec,
                "end_sec": seg.end_sec,
                "segment_index": seg.index,
                "content": texts[i],
                # sparse_vector omitted — auto-generated by Milvus BM25 function
                "dense_vector": dense_vecs[i],
                "extra": {
                    "frame_keys": seg.frame_keys,
                },
            }
        )

    await asyncio.to_thread(milvus.upsert, collection_name=SEGMENTS_COLLECTION, data=rows)

    logger.info(
        "Upserted %d segments for media_id=%s (kind=%s) → Milvus '%s'",
        len(segments),
        media_id,
        kind,
        SEGMENTS_COLLECTION,
    )
    return segments
