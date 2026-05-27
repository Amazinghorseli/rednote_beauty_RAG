"""
Streamlit Web 界面
"""
import streamlit as st
import numpy as np
from loguru import logger

from src.data.loader import NoteLoader
from src.entity.normalizer import SkinTypeNormalizer
from src.filter.skin_type import SkinTypeFilter
from src.filter.price import PriceFilter
from src.generation.recommender import Recommender
from src.config import TOP_K_RETRIEVAL, TOP_K_RERANK


def run_webui(hybrid_retriever, embedding_model):
    """启动 Streamlit Web 界面"""
    st.set_page_config(
        page_title="小红书美妆成分党 RAG",
        page_icon="💄",
        layout="wide",
    )

    recommender = Recommender()

    # ===== 侧边栏：用户信息 =====
    with st.sidebar:
        st.title("💄 美妆成分顾问")
        st.markdown("---")

        st.subheader("👤 你的信息（可选）")
        user_skin_type = st.selectbox(
            "肤质",
            ["", "油皮", "干皮", "混油", "混干", "中性", "敏感肌", "油痘肌"],
            index=0,
        )

        user_budget = st.number_input(
            "预算（元）",
            min_value=0,
            max_value=5000,
            value=0,
            step=50,
            help="填 0 表示不限预算",
        )

        user_ingredients = st.text_input(
            "正在使用的成分（逗号分隔）",
            placeholder="例如：A醇, 水杨酸, 烟酰胺",
            help="我会检测新推荐的产品和你现有成分是否冲突",
        )

        st.markdown("---")
        st.markdown("### 💡 提问示例")
        st.markdown("- 油痘肌求推荐控油精华")
        st.markdown("- 300以内的美白产品有哪些？")
        st.markdown("- 干皮敏感肌求温和面霜")
        st.markdown("- A醇搭配什么面霜好？")
        st.markdown("- 求推荐抗初老精华，400左右")

        st.markdown("---")
        st.caption("数据来源：小红书用户笔记 | 仅供学习参考")

    # ===== 主界面 =====
    st.title("🔍 小红书美妆成分党 RAG")
    st.markdown(
        "> 基于小红书海量美妆笔记的智能问答系统 — 输入你的肤质+需求+预算，"
        "AI 帮你从真实笔记中找到最适合的产品"
    )

    # 初始化聊天历史
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 显示历史消息
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 输入框
    if query := st.chat_input("说说你的肤质、需求和预算..."):
        # 显示用户问题
        with st.chat_message("user"):
            st.markdown(query)
        st.session_state.messages.append({"role": "user", "content": query})

        # 处理
        with st.chat_message("assistant"):
            with st.status("🤔 正在检索美妆笔记...") as status:
                # 1. 解析查询中的肤质和预算
                query_skin_types = SkinTypeNormalizer.get_skin_type_from_query(query)
                if user_skin_type:
                    query_skin_types.append(user_skin_type)

                price_range = None
                budget = user_budget if user_budget > 0 else None
                if budget:
                    price_range = (0, float(budget))
                else:
                    price_range = PriceFilter.parse_price_query(query)

                status.update(label="🔍 检索相关笔记...", state="running")

                # 2. 检索
                query_embedding = embedding_model.encode([query])
                query_embedding = np.array(query_embedding, dtype=np.float32)
                results = hybrid_retriever.search(query, query_embedding, top_k=TOP_K_RETRIEVAL)
                all_notes = [doc for doc, _ in results]

                if all_notes:
                    status.update(label="🧹 过滤中...", state="running")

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

                    status.update(label="🤖 生成推荐...", state="running")

                # 5. 生成推荐
                if not all_notes:
                    answer = "😅 没有找到匹配的笔记，试试调整肤质或预算条件？"
                else:
                    top_notes = all_notes[:TOP_K_RERANK]
                    user_ing_list = []
                    if user_ingredients:
                        user_ing_list = [ing.strip() for ing in user_ingredients.split(",")]

                    price_label = ""
                    if price_range:
                        low = int(price_range[0])
                        high = int(price_range[1]) if price_range[1] != float('inf') else "不限"
                        price_label = f"{low}-{high}元"

                    answer = recommender.generate(
                        query=query,
                        retrieved_notes=top_notes,
                        user_skin_type=", ".join(query_skin_types) if query_skin_types else "",
                        price_range=price_label,
                        user_ingredients=user_ing_list if user_ing_list else None,
                    )

                status.update(label="✅ 完成！", state="complete")

            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})

        # 显示检索到的参考笔记
        if all_notes and len(all_notes) > 0:
            with st.expander(f"📚 参考笔记（共 {len(all_notes)} 条）"):
                for i, note in enumerate(all_notes[:TOP_K_RERANK]):
                    with st.container():
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.markdown(f"**{i+1}. {note.get('title', '未命名')}**")
                            st.caption(note.get("content", "")[:200])
                        with col2:
                            ingredients = note.get("ingredients", [])
                            if ingredients:
                                st.markdown(f"🧴 {', '.join(ingredients[:4])}")
                            price = note.get("price_label", "")
                            if price:
                                st.markdown(f"💲 {price}")
                        st.divider()
