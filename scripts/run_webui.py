#!/usr/bin/env python
"""
Streamlit Web 界面启动脚本（被 main.py webui 调用）
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid import HybridRetriever
from src.app.webui import run_webui
from src.config import FAISS_INDEX_PATH, EMBEDDING_MODEL

logger.add("logs/webui.log", rotation="10 MB", level="INFO")

# 加载向量库
vector_store = VectorStore()
try:
    vector_store.load(FAISS_INDEX_PATH)
    logger.info(f"向量库已加载: {vector_store.size} 条")
except FileNotFoundError:
    logger.error("向量库不存在！请先运行: python main.py build")
    st.error("❌ 向量库不存在！请先在终端运行: python main.py build")
    st.stop()

# 加载 BM25
bm25 = BM25Retriever()
try:
    bm25.load(FAISS_INDEX_PATH)
    logger.info(f"BM25 已加载: {bm25.size} 条")
except FileNotFoundError:
    logger.warning("BM25 未加载")

# 加载 embedding 模型
from langchain_huggingface import HuggingFaceEmbeddings
logger.info(f"加载 Embedding 模型: {EMBEDDING_MODEL}")
embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# 构建混合检索器
hybrid_retriever = HybridRetriever(vector_store, bm25)

# 启动 Web 界面
run_webui(hybrid_retriever, embedding_model)
