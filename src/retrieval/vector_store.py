"""
向量检索模块：基于 FAISS 的向量存储与检索
"""
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import faiss
from loguru import logger

from src.config import EMBEDDING_MODEL, EMBEDDING_DIM


class VectorStore:
    """FAISS 向量存储与检索"""

    def __init__(self, dimension: int = EMBEDDING_DIM):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # 内积（余弦相似度）
        self.documents: List[Dict] = []  # 原始文档
        self.doc_ids: List[str] = []     # 文档 ID 列表

    @property
    def is_built(self) -> bool:
        return self.index.ntotal > 0

    @property
    def size(self) -> int:
        return self.index.ntotal

    def add_documents(self, documents: List[Dict], embeddings: np.ndarray):
        """
        添加文档到向量库

        Args:
            documents: 文档列表
            embeddings: 对应的嵌入向量 (n, dimension)
        """
        if len(documents) != len(embeddings):
            raise ValueError(f"文档数量({len(documents)})和向量数量({len(embeddings)})不匹配")

        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"向量维度({embeddings.shape[1]})与索引维度({self.dimension})不匹配")

        # 归一化（内积 ≈ 余弦相似度）
        faiss.normalize_L2(embeddings)

        self.index.add(embeddings)
        self.documents.extend(documents)
        self.doc_ids.extend([d.get("id", str(i)) for i, d in enumerate(documents)])

        logger.info(f"向量库已添加 {len(documents)} 条文档，总计 {self.size} 条")

    def search(self, query_embedding: np.ndarray, top_k: int = 15) -> List[Tuple[Dict, float]]:
        """
        检索最相似的文档

        Args:
            query_embedding: 查询向量 (1, dimension)
            top_k: 返回数量

        Returns:
            [(文档, 相似度), ...]
        """
        if self.index.ntotal == 0:
            logger.warning("向量库为空")
            return []

        actual_k = min(top_k, self.index.ntotal)

        # 归一化查询向量
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, actual_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            results.append((self.documents[idx], float(score)))

        return results

    def save(self, path: str):
        """保存向量索引和文档到磁盘"""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # 保存 FAISS 索引
        faiss.write_index(self.index, str(save_path / "index.faiss"))

        # 保存文档元数据
        metadata = {
            "documents": self.documents,
            "doc_ids": self.doc_ids,
            "dimension": self.dimension,
        }
        with open(save_path / "metadata.pkl", "wb") as f:
            pickle.dump(metadata, f)

        logger.info(f"向量库已保存到 {save_path}")

    def load(self, path: str):
        """从磁盘加载向量索引和文档"""
        load_path = Path(path)

        if not (load_path / "index.faiss").exists():
            raise FileNotFoundError(f"向量索引文件不存在: {load_path / 'index.faiss'}")

        self.index = faiss.read_index(str(load_path / "index.faiss"))

        with open(load_path / "metadata.pkl", "rb") as f:
            metadata = pickle.load(f)

        self.documents = metadata["documents"]
        self.doc_ids = metadata["doc_ids"]
        self.dimension = metadata["dimension"]

        logger.info(f"向量库已加载: {self.size} 条文档")

    def clear(self):
        """清空向量库"""
        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents = []
        self.doc_ids = []
        logger.info("向量库已清空")
