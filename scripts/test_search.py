#!/usr/bin/env python3
"""
搜索测试脚本：测试向量数据库搜索功能
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_processing.processor import DataProcessor


def main():
    parser = argparse.ArgumentParser(description="测试向量数据库搜索")
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="搜索查询"
    )
    parser.add_argument(
        "--vectorstore-path",
        type=str,
        default="./vectorstore/faiss",
        help="向量数据库路径"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="返回结果数量"
    )
    
    args = parser.parse_args()
    
    # 初始化数据处理器
    processor = DataProcessor(
        vectorstore_path=args.vectorstore_path,
    )
    
    # 搜索
    print(f"正在搜索: {args.query}")
    results = processor.search(args.query, k=args.k)
    
    print(f"\n找到 {len(results)} 个相关文档:\n")
    for i, doc in enumerate(results, 1):
        print(f"{'='*60}")
        print(f"结果 {i}:")
        print(f"来源: {doc.metadata.get('source', 'unknown')}")
        if 'page' in doc.metadata:
            print(f"页码: {doc.metadata['page']}")
        print(f"内容预览 ({len(doc.page_content)} 字符):")
        # 显示更多内容，但限制在合理长度
        preview = doc.page_content[:500] if len(doc.page_content) > 500 else doc.page_content
        print(preview)
        if len(doc.page_content) > 500:
            print("...")
        print()


if __name__ == "__main__":
    main()

