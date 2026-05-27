"""
成分冲突检测模块
"""
from typing import List, Dict, Tuple
from loguru import logger

from src.entity.normalizer import CONFLICT_PAIRS


class ConflictDetector:
    """检测产品成分之间的冲突"""

    @staticmethod
    def check_note_ingredients(ingredients: List[str]) -> List[Tuple[str, str]]:
        """
        检测单条笔记中的成分冲突

        Returns:
            [(成分A, 成分B), ...]
        """
        conflicts = []
        ings_set = set(ingredients)
        for pair_a, pair_b in CONFLICT_PAIRS:
            if pair_a in ings_set and pair_b in ings_set:
                conflicts.append((pair_a, pair_b))
        return conflicts

    @staticmethod
    def check_with_user_products(
        note_ingredients: List[str],
        user_ingredients: List[str],
    ) -> List[Tuple[str, str]]:
        """
        检测笔记产品与用户正在使用的产品之间的成分冲突

        Args:
            note_ingredients: 推荐产品的成分
            user_ingredients: 用户正在使用的产品的成分

        Returns:
            [(笔记成分, 用户成分)]
        """
        conflicts = []
        for pair_a, pair_b in CONFLICT_PAIRS:
            if pair_a in note_ingredients and pair_b in user_ingredients:
                conflicts.append((pair_a, pair_b))
            elif pair_b in note_ingredients and pair_a in user_ingredients:
                conflicts.append((pair_b, pair_a))
        return conflicts

    @staticmethod
    def flag_conflicts(
        results: List[Tuple[Dict, float]],
        user_ingredients: List[str] = None,
    ) -> List[Dict]:
        """
        标记检索结果中的成分冲突信息

        Returns:
            [{"doc": ..., "score": ..., "conflicts": [...]}, ...]
        """
        flagged = []
        for doc, score in results:
            ingredients = doc.get("ingredients", [])

            # 内部冲突
            internal_conflicts = ConflictDetector.check_note_ingredients(ingredients)

            # 与用户已有产品的冲突
            cross_conflicts = []
            if user_ingredients:
                cross_conflicts = ConflictDetector.check_with_user_products(
                    ingredients, user_ingredients
                )

            all_conflicts = internal_conflicts + cross_conflicts

            entry = {
                "doc": doc,
                "score": score,
                "has_conflict": len(all_conflicts) > 0,
                "conflicts": all_conflicts,
            }
            flagged.append(entry)

        conflict_count = sum(1 for r in flagged if r["has_conflict"])
        if conflict_count > 0:
            logger.info(f"成分冲突检测: {conflict_count}/{len(flagged)} 条存在成分冲突")

        return flagged
