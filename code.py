import os
from openai import OpenAI
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional, Tuple, Union

import PyPDF2
import markdown
import html2text
import json
from tqdm import tqdm
import tiktoken
import re
from bs4 import BeautifulSoup
from IPython.display import display, Code, Markdown

api_key = os.getenv("DEEPSEEK_API_KEY", "")   # 通过环境变量传入，勿硬编码
base_url="https://api.deepseek.com"
# 实例化openai客户端
client = OpenAI(api_key=api_key, base_url=base_url)


# 设置环境变量
os.environ['OPENAI_API_KEY'] = api_key
os.environ['OPENAI_BASE_URL']=base_url

# embedding 基类
class BaseEmbeddings:
    def __init__(self, path:str, is_api:bool)->None:
        """


        :param path:  如果是本地模型，path表示模型路径； 如果是api模式，path可以为空
        :param is_api: 表示是否使用api调用，如果为True， 表示通过API获取Embedding
        """
        self.path = path
        self.is_api = is_api

    def get_embedding(self, text:str, model:str)->List[float]:
        """

        抽象方法，用于获取文本的向量表示， 具体实现需要在子类中定义
        :param text: 需要转化为向量的文本
        :param model: 所使用的模型名称
        :return: list[flaot] 文本的向量表示
        """
        raise NotImplementedError

    @classmethod
    def cosine_similarity(cls, vector1:List[float], vector2:List[float])->float:
        """
        计算两个向量的余弦相似度
        :param vector1:
        :param vector2:
        :return: 余弦相似度，范围从-1到1， 越接近1表示向量越相似
        """
        dot_product = np.dot(vector1, vector2)
        magnitude = np.linalg.norm(vector1)*np.linalg.norm(vector2)
        if not magnitude:
            return 0
        return dot_product /magnitude


# 本地 embedding 实现（基于 sentence-transformers）
class LocalEmbeddings(BaseEmbeddings):
    def __init__(self, path: str, device: Optional[str] = None) -> None:
        """
        :param path: 本地模型路径；也可以直接写 HuggingFace 模型名（首次运行会自动下载），
                     例如 "BAAI/bge-small-zh-v1.5"
        :param device: 运行设备，"cpu" 或 "cuda"；为 None 时由 sentence-transformers 自动选择
        """
        super().__init__(path=path, is_api=False)
        # 延迟导入：只有真正使用本地模型时才需要安装 sentence-transformers / torch
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(path, device=device)

    def get_embedding(self, text: str, model: Optional[str] = None) -> List[float]:
        """
        获取单条文本的向量表示
        :param text: 需要转化为向量的文本
        :param model: 本地模式下忽略此参数，保留以兼容基类签名
        :return: 文本的向量表示
        """
        return self.model.encode(text, normalize_embeddings=True).tolist()

    def get_embeddings(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        批量获取文本的向量表示，本地模型一次编码多条比逐条调用快很多
        :param texts: 文本列表
        :param batch_size: 批大小
        :return: 向量列表
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return embeddings.tolist()


if __name__ == '__main__':
    # 示例：使用本地模型计算两句话的相似度
    embedder = LocalEmbeddings("BAAI/bge-small-zh-v1.5")
    v1 = embedder.get_embedding("我喜欢吃苹果")
    v2 = embedder.get_embedding("苹果是一种水果")
    print(LocalEmbeddings.cosine_similarity(v1, v2))
