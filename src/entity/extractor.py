"""
实体抽取模块：从笔记文本中提取成分、肤质、功效、价格等信息

支持两种模式：
  1. 规则抽取（轻量级，无需 LLM）
  2. LLM 抽取（更准确，但需要 API）
"""
import re
from typing import Dict, List, Optional, Tuple
from loguru import logger

from src.entity.normalizer import IngredientNormalizer, SkinTypeNormalizer


class EntityExtractor:
    """从笔记中抽取结构化实体信息"""

    # ============ 关键词词典 ============

    # 常见成分关键词（用于规则匹配）
    INGREDIENT_KEYWORDS = list(IngredientNormalizer.INGREDIENT_SYNONYM_MAP.keys())

    # 肤质关键词
    SKIN_TYPE_KEYWORDS = [
        "油皮", "油性", "干皮", "干性", "混油", "混干",
        "敏感肌", "敏感", "中性", "油痘肌", "痘肌", "痘痘肌"
    ]

    # 功效关键词
    EFFECT_KEYWORDS = {
        "美白": ["美白", "提亮", "淡斑", "去黄", "焕白", "亮肤", "肤色不均"],
        "抗老": ["抗老", "抗衰", "紧致", "淡化细纹", "去皱", "抗皱", "提升", "提拉"],
        "保湿": ["保湿", "补水", "滋润", "锁水", "水润"],
        "舒缓": ["舒缓", "修护", "修复", "维稳", "褪红", "抗炎", "消炎", "退红"],
        "控油": ["控油", "清爽", "去油", "平衡水油", "收敛毛孔"],
        "祛痘": ["祛痘", "去痘", "消痘", "闭口", "粉刺", "痘痘", "痘印"],
        "清洁": ["清洁", "深层清洁", "去角质", "去黑头"],
        "防晒": ["防晒", "防紫外线", "SPF", "PA"],
    }

    @staticmethod
    def extract_ingredients(text: str) -> List[str]:
        """从文本中提取成分（规则匹配）"""
        found = []
        for keyword in EntityExtractor.INGREDIENT_KEYWORDS:
            if keyword.lower() in text.lower():
                std = IngredientNormalizer.normalize(keyword)
                if std not in found:
                    found.append(std)
        return found

    @staticmethod
    def extract_skin_types(text: str) -> List[str]:
        """从文本中提取肤质信息"""
        found = []
        for keyword in EntityExtractor.SKIN_TYPE_KEYWORDS:
            if keyword in text:
                std = SkinTypeNormalizer.normalize(keyword)
                if std not in found:
                    found.append(std)
        return found

    @staticmethod
    def extract_effects(text: str) -> List[str]:
        """从文本中提取功效关键词"""
        found = []
        for effect, keywords in EntityExtractor.EFFECT_KEYWORDS.items():
            for kw in keywords:
                if kw in text:
                    if effect not in found:
                        found.append(effect)
                    break
        return found

    @staticmethod
    def extract_price(text: str) -> Optional[Tuple[str, float]]:
        """
        从文本中提取价格信息
        返回: ("范围描述", 数值) 如 ("100-200", 150.0)
        """
        # 匹配 "¥198"、"198元"、"价格 198" 等
        price_pattern = re.compile(r'(?:¥|￥|价格|售价|价位|约|大概)?\s*(\d{2,4})\s*(?:元|块|r|R)')
        matches = price_pattern.findall(text)
        if matches:
            prices = [int(m) for m in matches if 10 <= int(m) <= 9999]
            if prices:
                avg_price = sum(prices) / len(prices)
                price_min, price_max = min(prices), max(prices)
                if price_min == price_max:
                    return (f"{price_min}元", float(price_min))
                else:
                    return (f"{price_min}-{price_max}元", avg_price)

        # 范围匹配 "100-200元"、"100~200元"
        range_pattern = re.compile(r'(\d{2,4})\s*[-~—～]\s*(\d{2,4})\s*元')
        range_match = range_pattern.search(text)
        if range_match:
            low, high = int(range_match.group(1)), int(range_match.group(2))
            return (f"{low}-{high}元", float((low + high) / 2))

        return None

    @staticmethod
    def extract_product_name(text: str) -> Optional[str]:
        """从文本头部提取产品名称（通常第一行或标题）"""
        lines = text.strip().split('\n')
        for line in lines[:3]:
            line = line.strip()
            # 跳过纯 emoji/符号行
            if len(line) < 2:
                continue
            # 通常产品名在开头
            if len(line) <= 30 and not line.startswith(('#', 'http')):
                return line
        return None

    @staticmethod
    def extract_all(note: Dict) -> Dict:
        """
        从单条笔记中抽取全部实体信息
        返回更新后的 note 字典
        """
        text = note.get("search_text", "") or note.get("content", "") or note.get("title", "")

        ingredients = EntityExtractor.extract_ingredients(text)
        skin_types = EntityExtractor.extract_skin_types(text)
        effects = EntityExtractor.extract_effects(text)
        price = EntityExtractor.extract_price(text)

        note["ingredients"] = ingredients
        note["skin_types"] = skin_types
        note["effects"] = effects
        if price:
            note["price_label"] = price[0]
            note["price_value"] = price[1]

        logger.debug(f"实体抽取: [{note.get('title','')[:20]}] "
                     f"成分={ingredients}, 肤质={skin_types}, "
                     f"功效={effects}, 价格={price}")

        return note

    @staticmethod
    def batch_extract(notes: List[Dict]) -> List[Dict]:
        """批量抽取实体"""
        for i, note in enumerate(notes):
            notes[i] = EntityExtractor.extract_all(note)
        logger.info(f"实体抽取完成: {len(notes)} 条")
        return notes
