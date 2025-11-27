#!/usr/bin/env python3
"""
文档导入脚本：将教材、题目等文档导入向量数据库
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def main():
    parser = argparse.ArgumentParser(description="导入文档到向量数据库")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="输入文件或目录路径"
    )
    parser.add_argument(
        "--vectorstore-path",
        type=str,
        default="./vectorstore/faiss",
        help="向量数据库存储路径"
    )
    parser.add_argument(
        "--vectorstore-type",
        type=str,
        choices=["faiss", "chroma"],
        default="faiss",
        help="向量数据库类型"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="文本块大小"
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="文本块重叠大小"
    )
    parser.add_argument(
        "--source",
        type=str,
        help="文档来源（如：人教版高中数学必修一）"
    )
    parser.add_argument(
        "--enable-ocr",
        action="store_true",
        default=False,
        help="启用 OCR 功能（用于处理图片文件，需要 paddle/paddleocr）"
    )
    parser.add_argument(
        "--use-ocr-for-pdf",
        action="store_true",
        default=False,
        help="对 PDF 文件也使用 OCR（用于扫描版 PDF，需要 pdf2image 和 poppler）"
    )
    
    args = parser.parse_args()
    
    print(">>> 解析到的命令行参数:", args)

    # 避免仅查看 --help 时也加载全部依赖，将导入放在解析之后
    from src.data_processing.processor import DataProcessor

    ocr_status = "已启用" if args.enable_ocr else "已关闭"
    print(f">>> 正在初始化数据处理器（OCR: {ocr_status}）...", flush=True)
    # 初始化数据处理器
    processor = DataProcessor(
        vectorstore_type=args.vectorstore_type,
        vectorstore_path=args.vectorstore_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        enable_ocr=args.enable_ocr,
    )
    print(">>> 数据处理器初始化完成", flush=True)
    
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误: 路径不存在: {input_path}")
        sys.exit(1)
    
    # 准备元数据
    metadata = {}
    if args.source:
        metadata["source_name"] = args.source
    
    # 处理文件或目录
    documents = []
    
    print(f">>> 开始处理: {input_path} ({'文件' if input_path.is_file() else '目录'})", flush=True)

    if input_path.is_file():
        # 单个文件
        if input_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
            # 图片文件
            print(f">>> 检测到图片文件: {input_path.name}", flush=True)
            docs = processor.process_image(str(input_path), metadata)
        else:
            # 文档文件
            print(f">>> 检测到文档文件: {input_path.name}", flush=True)
            docs = processor.process_document(
                str(input_path), 
                metadata, 
                use_ocr_for_pdf=args.use_ocr_for_pdf
            )
        documents.extend(docs)
    
    elif input_path.is_dir():
        # 目录
        for file_path in sorted(input_path.iterdir()):
            if file_path.is_file():
                try:
                    if file_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                        print(f">>> [OCR] 处理图片: {file_path.name}", flush=True)
                        docs = processor.process_image(str(file_path), metadata)
                    else:
                        print(f">>> [DOC] 处理文件: {file_path.name}", flush=True)
                        docs = processor.process_document(
                            str(file_path), 
                            metadata,
                            use_ocr_for_pdf=args.use_ocr_for_pdf
                        )
                    documents.extend(docs)
                except Exception as e:
                    print(f"跳过文件 {file_path}: {e}")
    
    # 导入向量数据库
    if documents:
        processor.ingest_documents(documents, save=True)
        print(f"\n成功导入 {len(documents)} 个文档块")
    else:
        print("没有找到可处理的文档")


if __name__ == "__main__":
    main()

