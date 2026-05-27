"""
小红书美妆成分党 RAG — 全局配置
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ========== LLM 配置 ==========
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_PROVIDER = "qwen" if QWEN_API_KEY else "openai"  # qwen / openai
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-plus")

# ========== Embedding 配置 ==========
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5")
EMBEDDING_DIM = 1024  # bge-large-zh-v1.5 维度

# ========== 路径配置 ==========
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.getenv("DATA_PATH", os.path.join(BASE_DIR, "data", "notes.json"))
SAMPLE_DATA_PATH = os.path.join(BASE_DIR, "data", "sample_notes.json")
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", os.path.join(BASE_DIR, "data", "faiss_index"))

# ========== 检索配置 ==========
TOP_K_RETRIEVAL = 15       # 检索返回数量
TOP_K_RERANK = 5            # 最终返回给 LLM 的数量
HYBRID_WEIGHT_VECTOR = 0.5  # 混合检索中向量检索权重
HYBRID_WEIGHT_BM25 = 0.5    # 混合检索中 BM25 权重

# ========== 过滤配置 ==========
ENABLE_SKIN_TYPE_FILTER = True
ENABLE_PRICE_FILTER = True
ENABLE_CONFLICT_DETECTION = True
