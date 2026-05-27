"""
混合检索模块：向量检索 + BM25 加权融合
"""
from typing import List, Dict, Tuple
from loguru import logger

from src.config import TOP_K_RETRIEVAL, HYBRID_WEIGHT_VECTOR, HYBRID_WEIGHT_BM25
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_retriever import BM25Retriever


class HybridRetriever:
    """向量 + BM25 混合检索"""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
        vector_weight: float = HYBRID_WEIGHT_VECTOR,
        bm25_weight: float = HYBRID_WEIGHT_BM25,
    ):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

    def search(self, query: str, query_embedding=None, top_k: int = None) -> List[Tuple[Dict, float]]:
        """
        混合检索

        Args:
            query: 查询文本
            query_embedding: 查询向量（None 时自动从外部计算）
            top_k: 返回数量

        Returns:
            [(文档, 融合分数), ...]
        """
        if top_k is None:
            top_k = TOP_K_RETRIEVAL

        # 1. 向量检索
        vector_results = self.vector_store.search(query_embedding, top_k=top_k * 2) if query_embedding is not None else []

        # 2. BM25 检索
        bm25_results = self.bm25_retriever.search(query, top_k=top_k * 2) if self.bm25_retriever.is_built else []

        if not vector_results and not bm25_results:
            logger.warning("混合检索无结果")
            return []

        # 3. 分数归一化 + 融合
        score_map = {}  # doc_index -> 融合分数

        # 向量分数归一化
        if vector_results:
            v_max = max(s for _, s in vector_results) or 1.0
            v_min = min(s for _, s in vector_results)
            v_range = v_max - v_min if v_max != v_min else 1.0

            for doc, score in vector_results:
                normalized_v = (score - v_min) / v_range
                doc_id = id(doc)
                score_map[doc_id] = {
                    "doc": doc,
                    "vector_score": normalized_v,
                    "bm25_score": 0.0,
                }

        # BM25 分数归一化
        if bm25_results:
            b_max = max(s for _, s in bm25_results) or 1.0
            b_min = min(s for _, s in bm25_results)
            b_range = b_max - b_min if b_max != b_min else 1.0

            for doc, score in bm25_results:
                normalized_b = (score - b_min) / b_range
                doc_id = id(doc)
                if doc_id in score_map:
                    score_map[doc_id]["bm25_score"] = normalized_b
                else:
                    score_map[doc_id] = {
                        "doc": doc,
                        "vector_score": 0.0,
                        "bm25_score": normalized_b,
                    }

        # 4. 加权融合
        merged = []
        for doc_id, entry in score_map.items():
            hybrid_score = (
                self.vector_weight * entry["vector_score"]
                + self.bm25_weight * entry["bm25_score"]
            )
            merged.append((entry["doc"], hybrid_score))

        # 5. 排序取 top_k
        merged.sort(key=lambda x: x[1], reverse=True)
        merged = merged[:top_k]

        logger.info(f"混合检索: query='{query[:30]}', 返回 {len(merged)} 条")

        return merged
