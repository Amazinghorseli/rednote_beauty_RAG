"""
数据加载模块：支持加载原始 JSON 数据和示例数据
"""
import json
from pathlib import Path
from typing import List, Dict, Optional
from loguru import logger


class NoteLoader:
    """加载小红书笔记数据"""

    @staticmethod
    def load_json(file_path: str) -> List[Dict]:
        """
        从 JSON 文件加载笔记数据
        支持格式: List[Dict] 或 {"notes": [...]}
        """
        path = Path(file_path)
        if not path.exists():
            logger.warning(f"数据文件不存在: {file_path}")
            return []

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            notes = data
        elif isinstance(data, dict) and "notes" in data:
            notes = data["notes"]
        else:
            logger.error(f"不支持的数据格式: {file_path}")
            return []

        logger.info(f"已加载 {len(notes)} 条笔记 from {file_path}")
        return notes

    @staticmethod
    def load_sample() -> List[Dict]:
        """加载内置示例数据"""
        from src.config import SAMPLE_DATA_PATH
        return NoteLoader.load_json(SAMPLE_DATA_PATH)

    @staticmethod
    def save_json(notes: List[Dict], file_path: str):
        """将笔记数据保存为 JSON"""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"notes": notes}, f, ensure_ascii=False, indent=2)
        logger.info(f"已保存 {len(notes)} 条笔记到 {file_path}")

    @staticmethod
    def merge_notes(existing_path: str, new_notes: List[Dict]) -> List[Dict]:
        """合并新笔记到已有数据文件（去重）"""
        existing = NoteLoader.load_json(existing_path)
        existing_ids = {n.get("id", n.get("title", "")) for n in existing}

        merged = existing.copy()
        for note in new_notes:
            nid = note.get("id", note.get("title", ""))
            if nid not in existing_ids:
                merged.append(note)
                existing_ids.add(nid)

        logger.info(f"合并完成: 原有 {len(existing)} 条, 新增 {len(merged) - len(existing)} 条")
        return merged
