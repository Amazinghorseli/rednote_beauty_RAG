"""
命令行交互界面
"""
from typing import List, Dict
from loguru import logger
import numpy as np

from src.config import TOP_K_RETRIEVAL, TOP_K_RERANK
from src.data.loader import NoteLoader
from src.data.processor import NoteProcessor
from src.entity.extractor import EntityExtractor
from src.entity.normalizer import SkinTypeNormalizer
from src.retrieval.hybrid import HybridRetriever
from src.filter.skin_type import SkinTypeFilter
from src.filter.price import PriceFilter
from src.generation.recommender import Recommender


class BeautyRAGEngine:
    """美妆 RAG 引擎（CLI 用）"""

    def __init__(self):
        self.hybrid_retriever = None
        self.embedding_model = None
        self.recommender = Recommender()
        self.notes = []
        self.is_ready = False

    def initialize(self, vector_store, bm25_retriever, embedding_model):
        """初始化检索器"""
        self.hybrid_retriever = HybridRetriever(vector_store, bm25_retriever)
        self.embedding_model = embedding_model
        self.is_ready = True
        logger.info("RAG 引擎初始化完成")

    def search(self, query: str, top_k: int = TOP_K_RETRIEVAL):
        """检索相关笔记"""
        if not self.is_ready:
            return []

        # 计算查询向量
        query_embedding = self.embedding_model.encode([query])
        query_embedding = np.array(query_embedding, dtype=np.float32)

        # 混合检索
        results = self.hybrid_retriever.search(query, query_embedding, top_k=top_k)
        return [doc for doc, _ in results]

    def answer(self, query: str, user_skin_type: str = "", user_ingredients: str = "") -> str:
        """完整的问答流程"""
        if not self.is_ready:
            return "❌ 引擎未初始化，请先运行 build_db.py 构建数据库"

        # 1. 解析查询中的肤质和预算
        query_skin_types = SkinTypeNormalizer.get_skin_type_from_query(query)
        if user_skin_type:
            query_skin_types.append(user_skin_type)

        price_range = PriceFilter.parse_price_query(query)

        # 2. 检索
        all_notes = self.search(query, top_k=TOP_K_RETRIEVAL)
        if not all_notes:
            return "😅 没有找到相关笔记，试试其他关键词？"

        # 3. 肤质过滤
        if query_skin_types:
            all_notes = SkinTypeFilter.filter_and_rank(
                [(n, 1.0) for n in all_notes],
                query_skin_types,
            )
            all_notes = [n for n, _ in all_notes]

        # 4. 价格过滤
        if price_range:
            all_notes = PriceFilter.filter_by_price(
                [(n, 1.0) for n in all_notes],
                price_range,
            )
            all_notes = [n for n, _ in all_notes]

        if not all_notes:
            return "😅 过滤后没有匹配的笔记，试试放宽条件？"

        # 5. 取 top_k 给 LLM
        top_notes = all_notes[:TOP_K_RERANK]

        # 6. 解析用户现有成分
        user_ing_list = []
        if user_ingredients:
            user_ing_list = [ing.strip() for ing in user_ingredients.split(",")]

        # 7. 生成推荐
        price_label = f"{price_range[0]}-{price_range[1]}元" if price_range else ""
        answer = self.recommender.generate(
            query=query,
            retrieved_notes=top_notes,
            user_skin_type=", ".join(query_skin_types) if query_skin_types else "",
            price_range=price_label,
            user_ingredients=user_ing_list if user_ing_list else None,
        )

        return answer


def run_cli(engine: BeautyRAGEngine):
    """启动 CLI 聊天界面"""
    print("\n" + "=" * 50)
    print("  💄 小红书美妆成分党 RAG — 智能美妆顾问")
    print("=" * 50)
    print("输入 'exit' 退出, 'help' 查看提示")
    print()

    while True:
        try:
            query = input("\n👩 你的问题 > ").strip()
            if not query:
                continue
            if query.lower() in ("exit", "quit", "q"):
                print("👋 再见！祝你越来越美～")
                break
            if query.lower() == "help":
                print("""
💡 提问技巧：
  • 说明肤质：\"油痘肌求推荐控油精华\"
  • 说明预算：\"300以内的美白精华\"
  • 说明成分：\"我目前在用A醇，求推荐搭配的面霜\"
  • 组合提问：\"干皮敏感肌，预算200以内，求保湿面霜\"
                """)
                continue

            print("\n🔍 正在思考...")
            answer = engine.answer(query)
            print(f"\n💁 {answer}")

        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            logger.error(f"处理出错: {e}")
            print(f"❌ 出错了: {e}")
