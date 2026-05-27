"""
价格过滤模块
"""
from typing import List, Dict, Tuple, Optional
from loguru import logger


class PriceFilter:
    """价格范围过滤"""

    @staticmethod
    def parse_price_query(query: str) -> Optional[Tuple[float, float]]:
        """
        从查询中解析价格范围

        支持格式：
        - "预算200以内" → (0, 200)
        - "200以内" → (0, 200)
        - "100-200元" → (100, 200)
        - "300以上" → (300, float('inf'))
        - "100到200" → (100, 200)
        - "百元以内" → (0, 100)
        """
        query = query.strip()

        # "以内" → 上限
        import re

        # 百元以内/百元级别
        if "百元" in query or "百块" in query:
            if "以内" in query or "以下" in query or "左右" in query:
                return (0, 200)
            return (0, 300)

        # 千元以内
        if "千元" in query:
            if "以内" in query or "以下" in query:
                return (0, 1000)
            return (0, 1500)

        # "X以内" / "X以下" / "不超过X"
        m = re.search(r'(?:预算|不超过|低于|以内|以下).*?(\d{2,4})', query)
        if m:
            upper = int(m.group(1))
            return (0, upper)

        m = re.search(r'(\d{2,4})\s*(?:以内|以下|元以内|块以内|左右)', query)
        if m:
            upper = int(m.group(1))
            return (0, upper)

        # "X-Y" / "X到Y" / "X~Y" 范围
        m = re.search(r'(\d{2,4})\s*(?:[-~—～到])\s*(\d{2,4})', query)
        if m:
            return (int(m.group(1)), int(m.group(2)))

        # "X以上" / "超过X"
        m = re.search(r'(\d{2,4})\s*(?:以上|起步|起)', query)
        if m:
            return (int(m.group(1)), float('inf'))

        # 单独的 "预算XX"
        m = re.search(r'预算[约大概]?\s*(\d{2,4})', query)
        if m:
            v = int(m.group(1))
            return (0, v * 1.2)  # 预留 20% 缓冲

        return None

    @staticmethod
    def filter_by_price(
        results: List[Tuple[Dict, float]],
        price_range: Tuple[float, float],
    ) -> List[Tuple[Dict, float]]:
        """按价格过滤"""
        if not price_range:
            return results

        low, high = price_range
        filtered = []
        for doc, score in results:
            doc_price = doc.get("price_value")
            if doc_price is None:
                # 没有价格信息，保守保留但降权
                filtered.append((doc, score * 0.8))
            elif low <= doc_price <= high:
                filtered.append((doc, score))
            else:
                logger.debug(f"价格过滤: [{doc.get('title','')[:20]}] {doc_price}不在[{low},{high}]")

        logger.info(f"价格过滤: {len(results)} → {len(filtered)} 条")
        return filtered
