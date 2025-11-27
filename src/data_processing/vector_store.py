"""
向量数据库管理器：使用FAISS或Chroma存储和检索向量
"""

import os
from typing import List, Optional, Dict, Any
from pathlib import Path

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS, Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class VectorStoreManager:
    """向量数据库管理器"""
    
    def __init__(
        self,
        vectorstore_type: str = "faiss",
        persist_directory: Optional[str] = None,
        embedding_model: Optional[Embeddings] = None,
        use_local_embeddings: bool = True,
    ):
        """
        初始化向量数据库管理器
        
        Args:
            vectorstore_type: 向量数据库类型，'faiss' 或 'chroma'
            persist_directory: 持久化目录
            embedding_model: 嵌入模型，如果为None则根据use_local_embeddings选择
            use_local_embeddings: 是否使用本地嵌入模型（默认True，无需API配额）
        """
        self.vectorstore_type = vectorstore_type.lower()
        self.persist_directory = persist_directory
        
        # 初始化嵌入模型
        if embedding_model is None:
            if use_local_embeddings:
                # 使用本地嵌入模型（推荐：无需API，无配额限制）
                print(">>> 使用本地嵌入模型（sentence-transformers），无需API配额")
                # 设置 HuggingFace 镜像（如果网络慢）
                import os
                if 'HF_ENDPOINT' not in os.environ:
                    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
                    print(">>> 已设置 HuggingFace 镜像源以加速下载")
                self.embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                    model_kwargs={'device': 'cpu'},
                    encode_kwargs={'normalize_embeddings': True}
                )
            else:
                # 使用 OpenAI 嵌入模型（需要API配额）
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError(
                        "未找到 OPENAI_API_KEY。请设置环境变量 OPENAI_API_KEY 或在 .env 文件中配置。"
                    )
                print(">>> 使用 OpenAI 嵌入模型（需要API配额）")
                os.environ["OPENAI_API_KEY"] = api_key
                self.embeddings = OpenAIEmbeddings(
                    model="text-embedding-3-small"
                )
        else:
            self.embeddings = embedding_model
        
        self.vectorstore = None
        
        # 如果存在持久化目录，尝试加载
        if persist_directory and os.path.exists(persist_directory):
            self.load_vectorstore()
    
    def create_vectorstore(self, documents: List[Document]) -> None:
        """
        创建向量数据库
        
        Args:
            documents: Document列表
        """
        if not documents:
            raise ValueError("文档列表不能为空")
        
        print(f"正在创建向量数据库，文档数量: {len(documents)}")
        
        if self.vectorstore_type == "faiss":
            self.vectorstore = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
        elif self.vectorstore_type == "chroma":
            persist_path = self.persist_directory or "./vectorstore/chroma"
            self.vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=persist_path
            )
        else:
            raise ValueError(f"不支持的向量数据库类型: {self.vectorstore_type}")
        
        print("向量数据库创建完成")
    
    def add_documents(self, documents: List[Document]) -> None:
        """
        向现有向量数据库添加文档
        
        Args:
            documents: Document列表
        """
        if self.vectorstore is None:
            self.create_vectorstore(documents)
            return
        
        if self.vectorstore_type == "faiss":
            # FAISS需要重新创建（或者使用merge_from）
            new_vectorstore = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
            self.vectorstore.merge_from(new_vectorstore)
        elif self.vectorstore_type == "chroma":
            self.vectorstore.add_documents(documents)
        
        print(f"已添加 {len(documents)} 个文档到向量数据库")
    
    def save_vectorstore(self, path: Optional[str] = None) -> None:
        """
        保存向量数据库到磁盘
        
        Args:
            path: 保存路径，如果为None则使用persist_directory
        """
        if self.vectorstore is None:
            raise ValueError("向量数据库未初始化")
        
        save_path = path or self.persist_directory
        
        if self.vectorstore_type == "faiss":
            if save_path is None:
                save_path = "./vectorstore/faiss"
            os.makedirs(save_path, exist_ok=True)
            self.vectorstore.save_local(save_path)
            print(f"向量数据库已保存到: {save_path}")
        
        elif self.vectorstore_type == "chroma":
            # Chroma会自动持久化
            if save_path:
                # 如果需要移动到新位置
                pass
            print("向量数据库已持久化")
    
    def load_vectorstore(self, path: Optional[str] = None) -> None:
        """
        从磁盘加载向量数据库
        
        Args:
            path: 加载路径，如果为None则使用persist_directory
        """
        load_path = path or self.persist_directory
        
        if load_path is None or not os.path.exists(load_path):
            print(f"向量数据库不存在: {load_path}")
            return
        
        try:
            if self.vectorstore_type == "faiss":
                self.vectorstore = FAISS.load_local(
                    load_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            elif self.vectorstore_type == "chroma":
                self.vectorstore = Chroma(
                    persist_directory=load_path,
                    embedding_function=self.embeddings
                )
            
            print(f"向量数据库已加载: {load_path}")
        
        except Exception as e:
            print(f"加载向量数据库失败: {e}")
            self.vectorstore = None
    
    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        相似度搜索
        
        Args:
            query: 查询文本
            k: 返回的文档数量
            filter: 元数据过滤条件
            
        Returns:
            最相似的Document列表
        """
        if self.vectorstore is None:
            raise ValueError("向量数据库未初始化")
        
        if filter:
            return self.vectorstore.similarity_search(
                query, k=k, filter=filter
            )
        else:
            return self.vectorstore.similarity_search(query, k=k)
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
    ) -> List[tuple]:
        """
        相似度搜索并返回分数
        
        Args:
            query: 查询文本
            k: 返回的文档数量
            
        Returns:
            (Document, score) 元组列表
        """
        if self.vectorstore is None:
            raise ValueError("向量数据库未初始化")
        
        return self.vectorstore.similarity_search_with_score(query, k=k)
    
    def as_retriever(self, **kwargs):
        """
        转换为检索器（用于LangChain Agent）
        
        Args:
            **kwargs: 检索器参数
            
        Returns:
            Retriever对象
        """
        if self.vectorstore is None:
            raise ValueError("向量数据库未初始化")
        
        return self.vectorstore.as_retriever(**kwargs)

