#!/usr/bin/env python
"""基础测试"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_imports():
    """测试所有模块能否正常导入"""
    from src.config import LLM_PROVIDER, EMBEDDING_MODEL
    from src.data.loader import NoteLoader
    from src.data.processor import NoteProcessor
    from src.entity.extractor import EntityExtractor
    from src.entity.normalizer import IngredientNormalizer
    from src.filter.skin_type import SkinTypeFilter
    from src.filter.price import PriceFilter
    from src.filter.conflict import ConflictDetector
    from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt
    print("✅ 所有模块导入成功")


def test_entity_extraction():
    """测试实体抽取"""
    from src.entity.extractor import EntityExtractor

    note = {
        "title": "油痘肌抗炎精华测评",
        "content": "作为一个油痘肌，用了含有烟酰胺和水杨酸的精华。价格168元，控油效果不错，有美白提亮的效果。",
        "tags": ["油痘肌", "抗炎"],
    }

    from src.data.processor import NoteProcessor
    note["search_text"] = NoteProcessor.build_search_text(note)
    result = EntityExtractor.extract_all(note)

    assert "烟酰胺" in result.get("ingredients", []), f"应提取烟酰胺, 实际: {result.get('ingredients')}"
    assert "油痘肌" in result.get("skin_types", []), f"应提取油痘肌, 实际: {result.get('skin_types')}"
    assert "控油" in result.get("effects", []) or "美白" in result.get("effects", []), f"应提取功效, 实际: {result.get('effects')}"
    print(f"✅ 实体抽取测试通过: 成分={result['ingredients']}, 肤质={result['skin_types']}, 功效={result['effects']}")


def test_ingredient_normalization():
    """测试成分标准化"""
    from src.entity.normalizer import IngredientNormalizer

    assert IngredientNormalizer.normalize("VC") == "维生素C"
    assert IngredientNormalizer.normalize("A醇") == "视黄醇"
    assert IngredientNormalizer.normalize("玻尿酸") == "透明质酸"
    assert IngredientNormalizer.normalize("烟酰胺") == "烟酰胺"  # 已经是标准名
    print("✅ 成分标准化测试通过")


def test_price_parsing():
    """测试价格解析"""
    from src.filter.price import PriceFilter

    assert PriceFilter.parse_price_query("预算200以内") == (0, 200)
    assert PriceFilter.parse_price_query("100-300元") == (100, 300)
    assert PriceFilter.parse_price_query("300以上") == (300, float('inf'))
    print("✅ 价格解析测试通过")


def test_skin_type_filter():
    """测试肤质过滤"""
    from src.filter.skin_type import SkinTypeFilter

    # 油皮和混油应该兼容
    assert SkinTypeFilter.is_compatible("油皮", "混油")
    # 油皮和干皮应该不兼容
    assert not SkinTypeFilter.is_compatible("油皮", "干皮")
    # 敏感肌应该只兼容敏感肌
    assert SkinTypeFilter.is_compatible("敏感肌", "敏感肌")
    assert not SkinTypeFilter.is_compatible("敏感肌", "干皮")
    print("✅ 肤质过滤测试通过")


def test_conflict_detection():
    """测试成分冲突检测"""
    from src.filter.conflict import ConflictDetector

    conflicts = ConflictDetector.check_note_ingredients(["维生素C", "视黄醇"])
    assert len(conflicts) == 1, f"VC+A醇应冲突, 实际: {conflicts}"

    conflicts = ConflictDetector.check_note_ingredients(["透明质酸", "神经酰胺"])
    assert len(conflicts) == 0, f"保湿成分不应冲突, 实际: {conflicts}"
    print("✅ 冲突检测测试通过")


def test_data_loader():
    """测试数据加载"""
    from src.data.loader import NoteLoader

    notes = NoteLoader.load_sample()
    assert len(notes) > 0, "示例数据不应为空"
    assert all("title" in n for n in notes), "每条笔记应有标题"
    print(f"✅ 数据加载测试通过: {len(notes)} 条示例笔记")


if __name__ == "__main__":
    print("=" * 40)
    print("🧪 小红书美妆 RAG 测试")
    print("=" * 40)

    test_imports()
    test_entity_extraction()
    test_ingredient_normalization()
    test_price_parsing()
    test_skin_type_filter()
    test_conflict_detection()
    test_data_loader()

    print("\n" + "=" * 40)
    print("🎉 全部测试通过！")
    print("=" * 40)
