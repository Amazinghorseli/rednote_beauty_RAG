"""
推荐生成模块：调用 LLM 生成最终推荐
"""
from typing import List, Dict, Optional
from loguru import logger

from src.config import (
    LLM_PROVIDER, LLM_MODEL,
    QWEN_API_KEY, OPENAI_API_KEY,
    TOP_K_RERANK,
)
from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from src.filter.conflict import ConflictDetector


class LLMClient:
    """统一的 LLM 调用客户端"""

    def __init__(self):
        self.provider = LLM_PROVIDER

    def chat(self, messages: List[Dict], temperature: float = 0.7) -> str:
        """调用 LLM"""
        if self.provider == "qwen":
            return self._chat_qwen(messages, temperature)
        else:
            return self._chat_openai(messages, temperature)

    def _chat_qwen(self, messages: List[Dict], temperature: float) -> str:
        """调用通义千问"""
        import dashscope
        dashscope.api_key = QWEN_API_KEY

        response = dashscope.Generation.call(
            model=LLM_MODEL,
            messages=messages,
            temperature=temperature,
            result_format="message",
        )

        if response.status_code == 200:
            return response.output.choices[0].message.content
        else:
            logger.error(f"Qwen API 错误: {response.message}")
            return f"【API 调用失败】{response.message}"

    def _chat_openai(self, messages: List[Dict], temperature: float) -> str:
        """调用 OpenAI 兼容接口"""
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)

        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=temperature,
        )

        return response.choices[0].message.content


class Recommender:
    """推荐生成器"""

    def __init__(self):
        self.llm = LLMClient()

    def generate(
        self,
        query: str,
        retrieved_notes: List[Dict],
        user_skin_type: str = "",
        price_range: str = "",
        user_ingredients: List[str] = None,
    ) -> str:
        """
        生成推荐回答

        Args:
            query: 用户问题
            retrieved_notes: 检索到的笔记
            user_skin_type: 用户肤质
            price_range: 预算
            user_ingredients: 用户正在使用的成分

        Returns:
            LLM 生成的推荐文本
        """
        if not retrieved_notes:
            return "抱歉，没有检索到相关的笔记信息。请换个关键词试试～"

        # 1. 成分冲突检测
        conflict_results = ConflictDetector.flag_conflicts(
            [(note, 1.0) for note in retrieved_notes],
            user_ingredients,
        )

        # 2. 为有冲突的笔记添加标记
        for entry in conflict_results:
            if entry["has_conflict"]:
                conflict_info = "; ".join(
                    f"{a} ⚠️ {b}" for a, b in entry["conflicts"]
                )
                entry["doc"]["conflict_warning"] = conflict_info

        # 3. 构建 Prompt
        context_notes = retrieved_notes[:TOP_K_RERANK]
        user_prompt = build_user_prompt(query, context_notes, user_skin_type, price_range)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        # 4. 调用 LLM
        logger.info(f"调用 LLM: model={LLM_MODEL}, context_notes={len(context_notes)}")
        answer = self.llm.chat(messages)

        # 5. 附加成分冲突提醒
        conflict_notes = [e for e in conflict_results if e["has_conflict"]]
        if conflict_notes:
            conflict_section = "\n\n---\n⚠️ **成分冲突提醒**\n\n以下推荐产品与你正在使用的成分可能存在冲突：\n"
            for entry in conflict_notes[:3]:
                doc = entry["doc"]
                title = doc.get("title", "未命名")
                conflicts = "; ".join(f"{a} ↔ {b}" for a, b in entry["conflicts"])
                conflict_section += f"- **{title}**: {conflicts}\n"
            conflict_section += "\n建议交替使用（如早晚分开）或咨询专业人士。"
            answer += conflict_section

        return answer
