#!/usr/bin/env python
"""
小红书美妆成分党 RAG — 主入口

用法：
    python main.py seed      # 生成示例数据
    python main.py build     # 构建知识库
    python main.py cli       # 命令行交互
    python main.py webui     # Streamlit Web 界面
"""
import sys
import argparse
from pathlib import Path

# 确保项目根目录在 path 中
sys.path.insert(0, str(Path(__file__).parent))

from loguru import logger

logger.add("logs/app.log", rotation="10 MB", level="INFO")


def cmd_seed():
    """生成示例数据"""
    from scripts.seed_data import generate_seed_data
    generate_seed_data()


def cmd_build():
    """构建知识库"""
    from scripts.build_db import main as build_main
    build_main()


def cmd_cli():
    """启动 CLI"""
    import numpy as np
    from loguru import logger

    from src.retrieval.vector_store import VectorStore
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.hybrid import HybridRetriever
    from src.app.cli import BeautyRAGEngine, run_cli
    from src.config import FAISS_INDEX_PATH, EMBEDDING_MODEL

    print("=" * 50)
    print("  💄 小红书美妆成分党 RAG")
    print("=" * 50)

    # 加载向量库
    vector_store = VectorStore()
    try:
        vector_store.load(FAISS_INDEX_PATH)
        print(f"  ✅ 向量库已加载: {vector_store.size} 条")
    except FileNotFoundError:
        print("  ❌ 向量库不存在！请先运行: python main.py build")
        sys.exit(1)

    # 加载 BM25
    bm25 = BM25Retriever()
    try:
        bm25.load(FAISS_INDEX_PATH)
        print(f"  ✅ BM25 已加载: {bm25.size} 条")
    except FileNotFoundError:
        print("  ⚠️  BM25 未加载")

    # 加载 embedding 模型
    from langchain_huggingface import HuggingFaceEmbeddings
    print(f"  🧠 加载 Embedding 模型: {EMBEDDING_MODEL}")
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    # 初始化引擎
    engine = BeautyRAGEngine()
    engine.initialize(vector_store, bm25, embedding_model)
    print(f"  ✅ 引擎就绪，开始咨询吧！\n")

    run_cli(engine)


def cmd_webui():
    """启动 Streamlit Web 界面"""
    import sys
    from streamlit.web import cli as stcli

    # 直接用 streamlit run 启动 webui_app.py
    webui_path = Path(__file__).parent / "scripts" / "run_webui.py"
    sys.argv = ["streamlit", "run", str(webui_path)]
    sys.exit(stcli.main())


def main():
    parser = argparse.ArgumentParser(description="小红书美妆成分党 RAG")
    parser.add_argument(
        "command",
        choices=["seed", "build", "cli", "webui"],
        nargs="?",
        default="help",
        help="seed=生成示例数据 | build=构建知识库 | cli=命令行 | webui=Web界面",
    )
    args = parser.parse_args()

    commands = {
        "seed": cmd_seed,
        "build": cmd_build,
        "cli": cmd_cli,
        "webui": cmd_webui,
    }

    if args.command == "help" or args.command not in commands:
        parser.print_help()
        print("\n使用示例:")
        print("  python main.py seed     # 首先生成示例数据")
        print("  python main.py build    # 然后构建知识库")
        print("  python main.py cli      # 启动命令行问答")
        print("  python main.py webui    # 启动Web界面")
        return

    commands[args.command]()


if __name__ == "__main__":
    main()
