"""
文档加载器：支持PDF、Word、文本等格式
"""

import os
from typing import List, Dict, Optional
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_core.documents import Document


class DocumentLoader:
    """文档加载器，支持多种格式"""
    
    SUPPORTED_EXTENSIONS = {
        ".pdf": "pdf",
        ".txt": "text",
        ".docx": "word",
        ".doc": "word",
    }
    
    def __init__(self):
        """初始化文档加载器"""
        pass
    
    def load_file(self, file_path: str, metadata: Optional[Dict] = None) -> List[Document]:
        """
        加载单个文件
        
        Args:
            file_path: 文件路径
            metadata: 额外的元数据
            
        Returns:
            Document列表
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        ext = file_path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"不支持的文件格式: {ext}")
        
        # 基础元数据
        base_metadata = {
            "source": str(file_path),
            "file_name": file_path.name,
            "file_type": self.SUPPORTED_EXTENSIONS[ext],
        }
        
        if metadata:
            base_metadata.update(metadata)
        
        # 根据文件类型选择加载器
        try:
            if ext == ".pdf":
                loader = PyPDFLoader(str(file_path))
            elif ext == ".txt":
                loader = TextLoader(str(file_path), encoding="utf-8")
            elif ext in [".docx", ".doc"]:
                loader = UnstructuredWordDocumentLoader(str(file_path))
            else:
                raise ValueError(f"未实现的加载器: {ext}")
            
            documents = loader.load()
            
            # 过滤和清理文档
            filtered_documents = []
            for i, doc in enumerate(documents):
                # 添加页码信息
                doc.metadata.update(base_metadata)
                doc.metadata["page"] = i + 1
                
                # 过滤掉封面、版权页等无关内容
                text = doc.page_content.strip()
                
                # 跳过太短的文档块（可能是空白页或格式问题）
                if len(text) < 50:
                    continue
                
                # 跳过明显是封面/版权页的内容
                cover_keywords = [
                    "普通高中教科书",
                    "人民教育出版社",
                    "课程教材研究所",
                    "版权所有",
                    "定价",
                    "绿色印刷产品",
                    "全国优秀教材",
                    "http://www.pep.com.cn",
                    "邮编：100081",
                ]
                # 如果文档中超过3个关键词匹配，很可能是封面页
                if sum(1 for keyword in cover_keywords if keyword in text) >= 3:
                    continue
                
                # 跳过只包含出版社信息的页面
                if "人民教育出版社" in text and len(text) < 200:
                    continue
                
                filtered_documents.append(doc)
            
            print(f"  原始文档数: {len(documents)}, 过滤后: {len(filtered_documents)}")
            return filtered_documents
        
        except Exception as e:
            raise RuntimeError(f"加载文件失败 {file_path}: {e}")
    
    def load_directory(self, directory: str, metadata: Optional[Dict] = None) -> List[Document]:
        """
        加载目录下的所有支持的文件
        
        Args:
            directory: 目录路径
            metadata: 额外的元数据
            
        Returns:
            Document列表
        """
        directory = Path(directory)
        if not directory.exists() or not directory.is_dir():
            raise ValueError(f"目录不存在或不是目录: {directory}")
        
        all_documents = []
        
        for ext in self.SUPPORTED_EXTENSIONS.keys():
            for file_path in directory.glob(f"*{ext}"):
                try:
                    docs = self.load_file(str(file_path), metadata)
                    all_documents.extend(docs)
                except Exception as e:
                    print(f"跳过文件 {file_path}: {e}")
        
        return all_documents
    
    def load_text(self, text: str, metadata: Optional[Dict] = None) -> Document:
        """
        直接从文本创建Document
        
        Args:
            text: 文本内容
            metadata: 元数据
            
        Returns:
            Document对象
        """
        base_metadata = metadata or {}
        base_metadata.setdefault("source", "direct_input")
        base_metadata.setdefault("file_type", "text")
        
        return Document(page_content=text, metadata=base_metadata)

