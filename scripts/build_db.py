#!/usr/bin/env python
"""
构建美妆知识库：加载数据 → 实体抽取 → 构建向量库 + BM25

用法：
    python scripts/build_db.py                          # 使用示例数据
    python scripts/build_db.py --data path/to/notes.json # 使用自定义数据
"""
import sys
import argparse
from pathlib import Path
import numpy as np
from loguru import logger

# 添加项目根目录到 sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import FAISS_INDEX_PATH, EMBEDDING_MODEL, TOP_K_RETRIEVAL
from src.data.loader import NoteLoader
from src.data.processor import NoteProcessor
from src.entity.extractor import EntityExtractor
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_retriever import BM25Retriever


def load_embedding_model(model_name: str):
    """加载 embedding 模型"""
    from langchain_huggingface import HuggingFaceEmbeddings
    logger.info(f"加载 embedding 模型: {model_name}")
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return embeddings


def main():
    parser = argparse.ArgumentParser(description="构建小红书美妆知识库")
    parser.add_argument("--data", type=str, default=None, help="自定义数据 JSON 路径")
    parser.add_argument("--output", type=str, default=FAISS_INDEX_PATH, help="向量库输出路径")
    parser.add_argument("--model", type=str, default=EMBEDDING_MODEL, help="Embedding 模型名")
    args = parser.parse_args()

    logger.add("logs/build_db.log", rotation="10 MB", level="INFO")

    # ===== 1. 加载数据 =====
    print("\n" + "=" * 50)
    print("📦 第1步：加载数据")
    print("=" * 50)

    if args.data:
        notes = NoteLoader.load_json(args.data)
        if not notes:
            logger.error("自定义数据为空，尝试加载示例数据")
            notes = NoteLoader.load_sample()
    else:
        notes = NoteLoader.load_sample()

    if not notes:
        logger.error("没有找到任何数据！")
        print("❌ 数据加载失败，请确保 data/sample_notes.json 存在")
        sys.exit(1)

    print(f"   共加载 {len(notes)} 条笔记")

    # ===== 2. 预处理 =====
    print("\n" + "=" * 50)
    print("🧹 第2步：预处理 & 实体抽取")
    print("=" * 50)

    notes = NoteProcessor.batch_process(notes)
    notes = EntityExtractor.batch_extract(notes)
    print(f"   预处理完成: {len(notes)} 条有效笔记")

    # ===== 3. 加载 Embedding 模型 =====
    print("\n" + "=" * 50)
    print("🧠 第3步：加载 Embedding 模型")
    print("=" * 50)
    print(f"   模型: {args.model}")

    embedding_model = load_embedding_model(args.model)

    # ===== 4. 构建向量库 =====
    print("\n" + "=" * 50)
    print("🔍 第4步：构建向量库")
    print("=" * 50)

    texts = [note.get("search_text", note["title"]) for note in notes]
    print(f"   正在编码 {len(texts)} 条文本...")
    embeddings = embedding_model.encode(texts)
    embeddings = np.array(embeddings, dtype=np.float32)
    print(f"   向量维度: {embeddings.shape[1]}")

    vector_store = VectorStore(dimension=embeddings.shape[1])
    vector_store.add_documents(notes, embeddings)
    vector_store.save(args.output)
    print(f"   ✅ 向量库已保存到 {args.output}")

    # ===== 5. 构建 BM25 =====
    print("\n" + "=" * 50)
    print("📖 第5步：构建 BM25 索引")
    print("=" * 50)

    bm25 = BM25Retriever()
    bm25.build_corpus(notes)
    bm25.save(args.output)
    print(f"   ✅ BM25 已保存到 {args.output}")

    # ===== 6. 测试检索 =====
    print("\n" + "=" * 50)
    print("🧪 第6步：测试检索")
    print("=" * 50)

    test_queries = [
        "油痘肌求推荐精华",
        "干皮敏感肌保湿面霜",
        "300以内的美白精华",
        "A醇入门推荐",
    ]

    for query in test_queries:
        print(f"\n   🔍 查询: {query}")
        query_emb = embedding_model.encode([query])
        query_emb = np.array(query_emb, dtype=np.float32)

        results = vector_store.search(query_emb, top_k=3)
        if results:
            print(f"   向量检索 Top3:")
            for doc, score in results[:3]:
                title = doc.get("title", "")[:30]
                ings = ", ".join(doc.get("ingredients", [])[:3])
                print(f"      [{score:.3f}] {title} | 成分: {ings}")

    print("\n" + "=" * 50)
    print("✅ 知识库构建完成！")
    print("=" * 50)
    print(f"\n💡 现在可以运行以下命令启动:")
    print(f"   python main.py cli     # 命令行交互")
    print(f"   python main.py webui   # Streamlit Web 界面")
    print()


if __name__ == "__main__":
    main()
