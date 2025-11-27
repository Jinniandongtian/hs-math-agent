#!/usr/bin/env python3
"""
OCR测试脚本：测试图片OCR功能
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_processing.ocr_processor import OCRProcessor


def main():
    parser = argparse.ArgumentParser(description="测试OCR功能")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="图片路径"
    )
    
    args = parser.parse_args()
    
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"错误: 文件不存在: {image_path}")
        sys.exit(1)
    
    # 初始化OCR处理器
    print("正在初始化OCR处理器...")
    ocr = OCRProcessor()
    
    # 提取文字
    print(f"正在处理图片: {image_path}")
    text = ocr.extract_text(str(image_path))
    
    print("\n" + "="*50)
    print("OCR识别结果:")
    print("="*50)
    print(text)
    print("="*50)


if __name__ == "__main__":
    main()

