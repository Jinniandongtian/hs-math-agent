"""
OCR处理器：处理拍照的题目和试卷图片
支持PaddleOCR进行中文数学公式识别
"""

import os
from typing import List, Dict, Optional
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

try:
    from paddleocr import PaddleOCR
except ImportError:
    PaddleOCR = None


class OCRProcessor:
    """OCR处理器，用于从图片中提取文字"""
    
    def __init__(self, use_angle_cls: bool = True, lang: str = 'ch'):
        """
        初始化OCR处理器
        
        Args:
            use_angle_cls: 是否使用角度分类器
            lang: 语言类型，'ch'表示中英文混合
        """
        self.ocr = None
        self._use_angle_cls = use_angle_cls
        self._lang = lang

    def _ensure_ocr(self):
        """懒加载 PaddleOCR，避免导入阶段长时间阻塞"""
        if self.ocr is not None:
            return

        if PaddleOCR is None:
            raise RuntimeError("PaddleOCR 未安装，请先安装 paddleocr 相关依赖")

        try:
            print(">>> 正在初始化 PaddleOCR（首次运行将自动下载模型，需耐心等待）...")
            self.ocr = PaddleOCR(
                use_angle_cls=self._use_angle_cls,
                lang=self._lang,
                show_log=False
            )
            print(">>> PaddleOCR 初始化完成")
        except Exception as e:
            print(f"警告: PaddleOCR 初始化失败: {e}")
            print("将使用备用OCR方案")
            raise
    
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        图像预处理：提高OCR识别率
        
        Args:
            image_path: 图片路径
            
        Returns:
            处理后的图像数组
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法读取图片: {image_path}")
        
        # 转为灰度图
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 降噪
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # 二值化
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def extract_text(self, image_path: str, preprocess: bool = True) -> str:
        """
        从图片中提取文字
        
        Args:
            image_path: 图片路径
            preprocess: 是否进行图像预处理
            
        Returns:
            提取的文字内容
        """
        self._ensure_ocr()
        
        try:
            if preprocess:
                img = self.preprocess_image(image_path)
                result = self.ocr.ocr(img, cls=True)
            else:
                result = self.ocr.ocr(image_path, cls=True)
            
            if result is None or len(result) == 0:
                return ""
            
            # 合并所有识别结果
            texts = []
            for line in result[0]:
                if line and len(line) > 1:
                    text = line[1][0]  # 提取文字内容
                    confidence = line[1][1]  # 置信度
                    if confidence > 0.5:  # 过滤低置信度结果
                        texts.append(text)
            
            return "\n".join(texts)
        
        except Exception as e:
            print(f"OCR处理失败: {e}")
            return ""
    
    def extract_text_with_boxes(self, image_path: str) -> List[Dict]:
        """
        提取文字并返回位置信息（用于题目分割）
        
        Args:
            image_path: 图片路径
            
        Returns:
            包含文字和位置信息的列表
        """
        self._ensure_ocr()
        
        try:
            result = self.ocr.ocr(image_path, cls=True)
            
            if result is None or len(result) == 0:
                return []
            
            boxes = []
            for line in result[0]:
                if line and len(line) > 1:
                    box = line[0]  # 位置坐标
                    text = line[1][0]  # 文字
                    confidence = line[1][1]  # 置信度
                    
                    if confidence > 0.5:
                        boxes.append({
                            "text": text,
                            "box": box,
                            "confidence": confidence
                        })
            
            return boxes
        
        except Exception as e:
            print(f"OCR处理失败: {e}")
            return []
    
    def process_exam_image(self, image_path: str) -> Dict[str, any]:
        """
        处理试卷图片，尝试识别题目分割
        
        Args:
            image_path: 试卷图片路径
            
        Returns:
            包含题目列表的字典
        """
        self._ensure_ocr()
        boxes = self.extract_text_with_boxes(image_path)
        
        # 简单的题目分割策略：根据位置和内容判断
        # 可以通过识别题号（如"1."、"（1）"等）来分割
        questions = []
        current_question = []
        
        for item in boxes:
            text = item["text"].strip()
            # 检测题号模式
            if any(text.startswith(prefix) for prefix in ["1.", "2.", "3.", "4.", "5.", 
                                                          "（1）", "（2）", "（3）",
                                                          "一、", "二、", "三、"]):
                if current_question:
                    questions.append({
                        "question_number": len(questions) + 1,
                        "content": "\n".join(current_question)
                    })
                current_question = [text]
            else:
                current_question.append(text)
        
        # 添加最后一题
        if current_question:
            questions.append({
                "question_number": len(questions) + 1,
                "content": "\n".join(current_question)
            })
        
        return {
            "source": image_path,
            "total_questions": len(questions),
            "questions": questions,
            "full_text": "\n\n".join([q["content"] for q in questions])
        }

