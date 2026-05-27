"""
笔记预处理模块：清洗、分段、构建检索文本
"""
import re
from typing import Dict, List
from loguru import logger


class NoteProcessor:
    """笔记文本预处理"""

    @staticmethod
    def clean_text(text: str) -> str:
        """清洗文本：去多余空格、统一标点、去 emoji（可选）"""
        if not text:
            return ""
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'[【】]', '', text)
        return text

    @staticmethod
    def build_search_text(note: Dict) -> str:
        """
        构建用于检索的文本字段
        拼接：标题 + 正文摘要 + 标签 + 成分 + 功效
        """
        parts = []

        # 标题
        if note.get("title"):
            parts.append(note["title"])

        # 正文（取前 200 字）
        if note.get("content"):
            content = note["content"][:200]
            parts.append(content)

        # 标签
        if note.get("tags"):
            tags = " ".join(note["tags"]) if isinstance(note["tags"], list) else note["tags"]
            parts.append(tags)

        # 提取的成分（如果有）
        if note.get("ingredients"):
            ings = " ".join(note["ingredients"]) if isinstance(note["ingredients"], list) else note["ingredients"]
            parts.append(ings)

        # 功效
        if note.get("effects"):
            effs = " ".join(note["effects"]) if isinstance(note["effects"], list) else note["effects"]
            parts.append(effs)

        return "\n".join(p for p in parts if p)

    @staticmethod
    def validate_note(note: Dict) -> bool:
        """验证笔记数据结构是否完整"""
        required = ["title", "content"]
        for field in required:
            if field not in note or not note[field]:
                logger.warning(f"笔记缺少必要字段: {field}")
                return False
        return True

    @staticmethod
    def batch_process(notes: List[Dict]) -> List[Dict]:
        """批量处理笔记"""
        processed = []
        for note in notes:
            if not NoteProcessor.validate_note(note):
                continue

            note["search_text"] = NoteProcessor.build_search_text(note)
            if note.get("content"):
                note["content_clean"] = NoteProcessor.clean_text(note["content"])

            processed.append(note)

        logger.info(f"预处理完成: {len(processed)}/{len(notes)} 条有效")
        return processed
