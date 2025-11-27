"""
数据处理主流程：整合OCR、文档加载、切分、向量化
"""

import os
from typing import List, Optional, Dict, Any
from pathlib import Path

from dotenv import load_dotenv

from .document_loader import DocumentLoader
from .text_splitter import TextSplitter
from .vector_store import VectorStoreManager
from langchain_core.documents import Document

# 加载环境变量
load_dotenv()


class DataProcessor:
    """数据处理主类，整合所有处理步骤"""
    
    def __init__(
        self,
        vectorstore_type: str = "faiss",
        vectorstore_path: str = "./vectorstore/faiss",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        enable_ocr: bool = False,
        use_local_embeddings: bool = True,
    ):
        """
        初始化数据处理器
        
        Args:
            vectorstore_type: 向量数据库类型
            vectorstore_path: 向量数据库存储路径
            chunk_size: 文本块大小
            chunk_overlap: 文本块重叠大小
            enable_ocr: 是否启用 OCR（需要 paddle / paddleocr，默认关闭）
            use_local_embeddings: 是否使用本地嵌入模型（默认True，无需API配额）
        """
        # 为避免在不需要 OCR 时也强制加载 paddle/paddleocr，这里只在需要时懒加载
        self._enable_ocr = enable_ocr
        self.ocr_processor = None
        self.document_loader = DocumentLoader()
        self.text_splitter = TextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        self.vector_store = VectorStoreManager(
            vectorstore_type=vectorstore_type,
            persist_directory=vectorstore_path,
            use_local_embeddings=use_local_embeddings
        )
    
    def process_image(self, image_path: str, metadata: Optional[Dict] = None) -> List[Document]:
        """
        处理图片：OCR提取文字并转换为Document
        
        Args:
            image_path: 图片路径
            metadata: 额外的元数据
            
        Returns:
            Document列表
        """
        if not self._enable_ocr:
            raise RuntimeError("当前 DataProcessor 未启用 OCR（enable_ocr=False），无法处理图片")

        # 懒加载 OCRProcessor，避免在不需要时加载 paddle/paddleocr
        if self.ocr_processor is None:
            from .ocr_processor import OCRProcessor  # 延迟导入
            self.ocr_processor = OCRProcessor()

        print(f"正在处理图片: {image_path}")
        
        # OCR提取文字
        text = self.ocr_processor.extract_text(image_path)
        
        if not text:
            raise ValueError(f"无法从图片中提取文字: {image_path}")
        
        # 创建Document
        base_metadata = {
            "source": image_path,
            "file_type": "image",
            "processed_by": "ocr",
        }
        if metadata:
            base_metadata.update(metadata)
        
        document = Document(page_content=text, metadata=base_metadata)
        
        # 切分文本
        documents = self.text_splitter.split_documents([document])
        
        print(f"图片处理完成，生成 {len(documents)} 个文档块")
        return documents
    
    def process_exam_image(self, image_path: str, metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """
        处理试卷图片：识别题目并分割
        
        Args:
            image_path: 试卷图片路径
            metadata: 额外的元数据
            
        Returns:
            包含题目列表和处理结果的字典
        """
        if not self._enable_ocr:
            raise RuntimeError("当前 DataProcessor 未启用 OCR（enable_ocr=False），无法处理试卷图片")

        if self.ocr_processor is None:
            from .ocr_processor import OCRProcessor
            self.ocr_processor = OCRProcessor()

        print(f"正在处理试卷图片: {image_path}")
        
        # 使用OCR处理试卷
        exam_data = self.ocr_processor.process_exam_image(image_path)
        
        # 为每道题创建Document
        question_documents = []
        for q in exam_data["questions"]:
            base_metadata = {
                "source": image_path,
                "file_type": "exam_image",
                "question_number": q["question_number"],
                "type": "question",
            }
            if metadata:
                base_metadata.update(metadata)
            
            doc = Document(
                page_content=q["content"],
                metadata=base_metadata
            )
            question_documents.append(doc)
        
        exam_data["documents"] = question_documents
        print(f"试卷处理完成，识别到 {exam_data['total_questions']} 道题目")
        
        return exam_data
    
    def process_document(self, file_path: str, metadata: Optional[Dict] = None, use_ocr_for_pdf: bool = False) -> List[Document]:
        """
        处理文档文件（PDF、Word、文本等）
        
        Args:
            file_path: 文件路径
            metadata: 额外的元数据
            use_ocr_for_pdf: 是否对 PDF 使用 OCR（用于扫描版 PDF）
            
        Returns:
            Document列表
        """
        print(f"正在处理文档: {file_path}")
        
        file_path_obj = Path(file_path)
        
        # 如果是 PDF 且需要 OCR（扫描版 PDF）
        if file_path_obj.suffix.lower() == ".pdf" and use_ocr_for_pdf and self._enable_ocr:
            print(">>> 检测到扫描版 PDF，使用 OCR 处理...")
            # 将 PDF 转换为图片，然后使用 OCR
            return self._process_pdf_with_ocr(file_path, metadata)
        
        # 正常处理（直接提取文本）
        documents = self.document_loader.load_file(file_path, metadata)
        
        # 检查 PDF 是否可能没有文本层（扫描版）
        if file_path_obj.suffix.lower() == ".pdf" and not use_ocr_for_pdf:
            total_text_length = sum(len(doc.page_content) for doc in documents)
            if total_text_length < 100:  # 如果提取的文本很少，可能是扫描版
                print(">>> 警告: PDF 提取的文本很少，可能是扫描版 PDF")
                print(">>> 提示: 如果这是扫描版 PDF，请使用 --use-ocr-for-pdf 参数")
        
        # 切分文档
        split_documents = self.text_splitter.split_documents(documents)
        
        print(f"文档处理完成，生成 {len(split_documents)} 个文档块")
        return split_documents
    
    def _process_pdf_with_ocr(self, pdf_path: str, metadata: Optional[Dict] = None) -> List[Document]:
        """
        将 PDF 转换为图片后使用 OCR 处理（用于扫描版 PDF）
        
        Args:
            pdf_path: PDF 文件路径
            metadata: 元数据
            
        Returns:
            Document列表
        """
        try:
            from pdf2image import convert_from_path
        except ImportError:
            raise ImportError(
                "处理扫描版 PDF 需要 pdf2image 库。请安装: pip install pdf2image\n"
                "注意: 还需要系统安装 poppler: brew install poppler (macOS) 或 apt-get install poppler-utils (Linux)"
            )
        
        # 懒加载 OCRProcessor
        if self.ocr_processor is None:
            from .ocr_processor import OCRProcessor
            self.ocr_processor = OCRProcessor()
        
        print(f">>> 正在将 PDF 转换为图片...")

        # 尝试自动定位 poppler 路径
        poppler_path = os.environ.get("POPPLER_PATH")
        if not poppler_path:
            from shutil import which

            pdftoppm_path = which("pdftoppm")
            if pdftoppm_path:
                poppler_path = str(Path(pdftoppm_path).parent)

        if not poppler_path:
            raise RuntimeError(
                "未找到 Poppler，可通过以下方式之一解决：\n"
                "1) 在 PATH 中安装 pdftoppm（conda install -c conda-forge poppler）\n"
                "2) 设置环境变量 POPPLER_PATH 指向 poppler bin 目录"
            )

        # 将 PDF 转换为图片
        images = convert_from_path(pdf_path, dpi=200, poppler_path=poppler_path)
        print(f">>> PDF 共 {len(images)} 页，开始 OCR 识别...")
        
        all_texts = []
        for i, image in enumerate(images, 1):
            # 保存临时图片
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
                image.save(tmp_file.name, 'PNG')
                tmp_path = tmp_file.name
            
            try:
                # OCR 识别
                text = self.ocr_processor.extract_text(tmp_path)
                if text:
                    all_texts.append(text)
                    print(f"  第 {i}/{len(images)} 页识别完成")
            finally:
                # 删除临时文件
                os.unlink(tmp_path)
        
        # 合并所有页面的文本
        full_text = "\n\n".join(all_texts)
        
        # 创建 Document
        base_metadata = {
            "source": pdf_path,
            "file_type": "pdf_ocr",
            "processed_by": "ocr",
        }
        if metadata:
            base_metadata.update(metadata)
        
        document = Document(page_content=full_text, metadata=base_metadata)
        
        # 切分文本
        documents = self.text_splitter.split_documents([document])
        
        print(f">>> OCR 处理完成，生成 {len(documents)} 个文档块")
        return documents
    
    def process_text(self, text: str, metadata: Optional[Dict] = None) -> List[Document]:
        """
        处理纯文本
        
        Args:
            text: 文本内容
            metadata: 元数据
            
        Returns:
            Document列表
        """
        # 创建Document
        document = self.document_loader.load_text(text, metadata)
        
        # 切分文本
        documents = self.text_splitter.split_documents([document])
        
        return documents
    
    def ingest_documents(
        self,
        documents: List[Document],
        save: bool = True,
    ) -> None:
        """
        将文档导入向量数据库
        
        Args:
            documents: Document列表
            save: 是否保存向量数据库
        """
        if not documents:
            print("警告: 文档列表为空")
            return
        
        print(f"正在将 {len(documents)} 个文档导入向量数据库...")
        
        # 添加到向量数据库
        self.vector_store.add_documents(documents)
        
        # 保存
        if save:
            self.vector_store.save_vectorstore()
        
        print("文档导入完成")
    
    def search(self, query: str, k: int = 4) -> List[Document]:
        """
        在向量数据库中搜索
        
        Args:
            query: 查询文本
            k: 返回的文档数量
            
        Returns:
            最相似的Document列表
        """
        return self.vector_store.similarity_search(query, k=k)
    
    def get_retriever(self, **kwargs):
        """
        获取检索器（用于Agent）
        
        Args:
            **kwargs: 检索器参数
            
        Returns:
            Retriever对象
        """
        return self.vector_store.as_retriever(**kwargs)

