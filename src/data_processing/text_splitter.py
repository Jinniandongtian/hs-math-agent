"""
文本切分器：将长文档切分成适合向量化的块
针对数学内容进行优化
"""

from typing import List, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class TextSplitter:
    """文本切分器，针对数学内容优化"""
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None,
    ):
        """
        初始化文本切分器
        
        Args:
            chunk_size: 每个块的最大字符数
            chunk_overlap: 块之间的重叠字符数
            separators: 分隔符列表，按优先级排序
        """
        # 针对数学内容的默认分隔符
        default_separators = [
            "\n\n\n",  # 三个换行（题目之间）
            "\n\n",    # 两个换行（段落之间）
            "\n",      # 单个换行
            "。",      # 中文句号
            "；",      # 中文分号
            "，",      # 中文逗号
            ". ",      # 英文句号+空格
            " ",       # 空格
            "",        # 字符级别
        ]
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators or default_separators,
            length_function=len,
        )
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        切分文档列表
        
        Args:
            documents: Document列表
            
        Returns:
            切分后的Document列表
        """
        split_docs = self.splitter.split_documents(documents)
        
        # 过滤掉质量不高的文档块
        filtered_docs = []
        for doc in split_docs:
            text = doc.page_content.strip()
            
            # 跳过太短的块
            if len(text) < 100:
                continue
            
            # 跳过只包含标点符号和空格的块
            if len(text.replace(" ", "").replace("\n", "").replace("\t", "")) < 50:
                continue
            
            # 跳过明显是格式标记的块（如只有页码、章节号等）
            if text.count("\n") > len(text) / 10:  # 换行符太多，可能是格式问题
                continue
            
            filtered_docs.append(doc)
        
        return filtered_docs
    
    def split_text(self, text: str) -> List[str]:
        """
        切分文本
        
        Args:
            text: 文本内容
            
        Returns:
            切分后的文本列表
        """
        return self.splitter.split_text(text)
    
    def split_questions(self, text: str) -> List[Document]:
        """
        专门用于切分题目文本，尝试保持题目完整性
        
        Args:
            text: 题目文本
            
        Returns:
            Document列表，每个Document代表一道题或相关题目
        """
        # 尝试按题号分割
        import re
        
        # 匹配题号模式
        question_patterns = [
            r"^\d+[\.、]\s*",  # 1. 或 1、
            r"^（\d+）\s*",     # （1）
            r"^[一二三四五六七八九十]+[、．]\s*",  # 一、或一．
        ]
        
        questions = []
        current_question = []
        lines = text.split("\n")
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # 检查是否是新的题目
            is_new_question = any(re.match(pattern, line) for pattern in question_patterns)
            
            if is_new_question and current_question:
                # 保存当前题目
                questions.append("\n".join(current_question))
                current_question = [line]
            else:
                current_question.append(line)
        
        # 添加最后一题
        if current_question:
            questions.append("\n".join(current_question))
        
        # 如果无法按题号分割，使用默认切分
        if len(questions) <= 1:
            return self.split_documents([Document(page_content=text)])
        
        # 转换为Document列表
        docs = []
        for i, q in enumerate(questions):
            docs.append(Document(
                page_content=q,
                metadata={"question_index": i + 1, "type": "question"}
            ))
        
        return docs

