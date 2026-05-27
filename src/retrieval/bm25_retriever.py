"""
BM25 检索模块：关键词匹配检索
"""
import pickle
import jieba
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from loguru import logger

from rank_bm25 import BM25Okapi


class BM25Retriever:
    """BM25 关键词检索"""

    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.documents: List[Dict] = []
        self.corpus: List[List[str]] = []  # 分词后的语料

    @property
    def is_built(self) -> bool:
        return self.bm25 is not None

    @property
    def size(self) -> int:
        return len(self.documents)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """中文分词"""
        return list(jieba.cut(text))

    def build_corpus(self, documents: List[Dict], text_field: str = "search_text"):
        """
        构建 BM25 语料库

        Args:
            documents: 文档列表
            text_field: 用于检索的文本字段名
        """
        self.documents = documents
        self.corpus = []

        for doc in documents:
            text = doc.get(text_field, doc.get("title", "") + " " + doc.get("content", ""))
            tokens = self.tokenize(text)
            self.corpus.append(tokens)

        self.bm25 = BM25Okapi(self.corpus)
        logger.info(f"BM25 语料库构建完成: {len(documents)} 条")

    def search(self, query: str, top_k: int = 15) -> List[Tuple[Dict, float]]:
        """
        BM25 检索

        Args:
            query: 查询文本
            top_k: 返回数量

        Returns:
            [(文档, 分数), ...]
        """
        if not self.is_built:
            logger.warning("BM25 未构建")
            return []

        query_tokens = self.tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        # 按分数排序取 top_k
        actual_k = min(top_k, len(self.documents))
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:actual_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.documents[idx], float(scores[idx])))

        return results

    def save(self, path: str):
        """保存到磁盘"""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "documents": self.documents,
            "corpus": self.corpus,
        }
        with open(save_path / "bm25_data.pkl", "wb") as f:
            pickle.dump(data, f)

        logger.info(f"BM25 数据已保存到 {save_path}")

    def load(self, path: str):
        """从磁盘加载"""
        load_path = Path(path)
        pkl_path = load_path / "bm25_data.pkl"

        if not pkl_path.exists():
            raise FileNotFoundError(f"BM25 数据文件不存在: {pkl_path}")

        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        self.documents = data["documents"]
        self.corpus = data["corpus"]
        self.bm25 = BM25Okapi(self.corpus)

        logger.info(f"BM25 已加载: {len(self.documents)} 条文档")
