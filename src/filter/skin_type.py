"""
肤质匹配过滤模块
"""
from typing import List, Dict, Tuple
from loguru import logger

from src.entity.normalizer import SKIN_TYPE_CAUTIONS


class SkinTypeFilter:
    """
    肤质匹配过滤

    核心逻辑：
    - 用户的肤质 vs 笔记中提到的适用肤质
    - 如果笔记成分中包含该肤质"谨慎使用"的成分，降低分数
    """

    # 肤质兼容性矩阵（主 -> 可接受）
    SKIN_TYPE_COMPATIBILITY = {
        "油皮": ["油皮", "混油", "中性"],
        "混油": ["混油", "油皮", "中性"],
        "混干": ["混干", "干皮", "中性"],
        "干皮": ["干皮", "混干", "中性"],
        "中性": ["中性", "油皮", "干皮", "混油", "混干"],
        "敏感肌": ["敏感肌"],
        "油痘肌": ["油痘肌", "油皮", "混油"],
    }

    @staticmethod
    def is_compatible(user_skin_type: str, note_skin_type: str) -> bool:
        """判断肤质是否兼容"""
        if user_skin_type in SkinTypeFilter.SKIN_TYPE_COMPATIBILITY:
            return note_skin_type in SkinTypeFilter.SKIN_TYPE_COMPATIBILITY[user_skin_type]
        return True  # 未知肤质默认兼容

    @staticmethod
    def has_cautions(user_skin_type: str, ingredients: List[str]) -> List[str]:
        """检查成分中是否有该肤质慎用的成分"""
        if user_skin_type not in SKIN_TYPE_CAUTIONS:
            return []

        caution_ingredients = SKIN_TYPE_CAUTIONS[user_skin_type]
        found = [ing for ing in ingredients if ing in caution_ingredients]
        return found

    @staticmethod
    def filter_and_rank(
        results: List[Tuple[Dict, float]],
        user_skin_types: List[str],
    ) -> List[Tuple[Dict, float]]:
        """
        根据肤质过滤并重新排序

        Returns:
            过滤/排序后的 [(文档, 调整后分数)]
        """
        if not user_skin_types:
            return results

        filtered = []
        for doc, score in results:
            doc_skin_types = doc.get("skin_types", [])
            ingredients = doc.get("ingredients", [])

            # 如果笔记标注了肤质，检查兼容性
            if doc_skin_types:
                compatible = any(
                    SkinTypeFilter.is_compatible(user_st, doc_st)
                    for user_st in user_skin_types
                    for doc_st in doc_skin_types
                )
                if not compatible:
                    continue  # 不兼容，过滤掉

            # 检查慎用成分 → 降分
            for user_st in user_skin_types:
                cautions = SkinTypeFilter.has_cautions(user_st, ingredients)
                if cautions:
                    penalty = len(cautions) * 0.1
                    score = max(score - penalty, 0.0)
                    logger.debug(f"成分冲突降分: {doc.get('title','')[:20]} 慎用={cautions}")

            filtered.append((doc, score))

        # 按调整后分数重排
        filtered.sort(key=lambda x: x[1], reverse=True)

        logger.info(f"肤质过滤: {len(results)} → {len(filtered)} 条")
        return filtered
