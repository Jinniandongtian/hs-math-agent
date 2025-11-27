#!/usr/bin/env python3
"""
试卷导入脚本：处理试卷图片，识别题目并导入向量数据库
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_processing.processor import DataProcessor


def main():
    parser = argparse.ArgumentParser(description="导入试卷到向量数据库")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="试卷图片路径"
    )
    parser.add_argument(
        "--vectorstore-path",
        type=str,
        default="./vectorstore/faiss",
        help="向量数据库存储路径"
    )
    parser.add_argument(
        "--exam-name",
        type=str,
        help="试卷名称（如：2024年高考数学试卷）"
    )
    
    args = parser.parse_args()
    
    # 初始化数据处理器
    processor = DataProcessor(
        vectorstore_path=args.vectorstore_path,
    )
    
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误: 文件不存在: {input_path}")
        sys.exit(1)
    
    # 准备元数据
    metadata = {
        "type": "exam",
    }
    if args.exam_name:
        metadata["exam_name"] = args.exam_name
    
    # 处理试卷
    exam_data = processor.process_exam_image(str(input_path), metadata)
    
    # 导入向量数据库
    if exam_data["documents"]:
        processor.ingest_documents(exam_data["documents"], save=True)
        print(f"\n成功导入试卷，共 {exam_data['total_questions']} 道题目")
        print(f"生成 {len(exam_data['documents'])} 个文档块")
    else:
        print("未能识别到题目")


if __name__ == "__main__":
    main()

