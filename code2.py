import os
from typing import List

from code import BaseEmbeddings


class VectorStore:
    def __init__(self, document: List[str]=None)->None:
        """
        初始化向量存储类，存储文档和对应的向量表示
        :param document: 文档列表，默认为空
        """
        if document is None:
            document = []
        self.document = document # 存储文档内容
        self.vectors =  []  # 存储文档的向量表示

    def get_vector(self, EmbeddingModel: BaseEmbeddings)->List[List[float]]:

        """
        使用传入的EmbeddingModel将文档向量化

        :param EmbeddingModel: 传入的用于生成向量的模型（需继承BaseEmbeddings类）
        :return: 返回文档对应的向量列表
        """
        # 遍历所有文档，获取每个文档的向量表示
        self.vectors = [EmbeddingModel.get_embedding(doc) for doc in self.document]
        return self.vectors

    def persist(self,path:str='storge'):
        """
        将文档和对应的向量表示持久化到本地目录中，以便后续加载使用
        :param path: 存储路径，默认‘storge'
        :return:
        """
        if not os.path.exists(path):
            os.makedirs(path)
        # 保存向量为numpy文件
        np.save(os.path.join(path, 'vector.npy'), self.vectors)
        # 将文档内容存储到文本文件中
        with open(os.path.join(path,'document.txt'), 'w', encoding='utf-8') as f:
            for doc in self.document:
                f.write(f"{doc}\n")

    def load_vetor(self,path:str='storge'):
        """
        从本地加载之前保存地文档和向量数据
        :param path: 存储路径，默认‘storge'
        :return:
        """
        # 加载保存的向量数据
        self.vectors = np.load(os.path.join(path, 'vector.npy')).tolist()
        # 加载文档内容
        with open(os.path.join(path, 'document.txt'), 'r', encoding='utf-8') as f:
            self.document = [line.strip() for line in f.readlines()]


    def get_similarity(self, vector1: List[float], vector2: List[float]) -> float:
        """
        计算两个向量的余弦相似度
        :param vector1: 第一个向量
        :param vector2: 第二个向量
        :return: 返回两个向量的余弦相似度，范围从-1 到1
        """

        dot_product = np.dot(vector1, vector2
        magnitude = np.linalg.norm(vector1)* np.linalg.norm(vector2)
        if not magnitude:
            return  0
        return dot_product/magnitude

    def query(self, query:str, EmbeddingModel: BaseEmbeddings,k:int=1)->List[float]:
        """
        根据用户的查询文本，检索最相关的文档片段
        :param query: 用户的查询文本
        :param EmbeddingModel: 用于查询向量化的嵌入模型
        :param k: 返回最相似的文档数量，默认为1
        :return: 返回最相似的文档列表
        """

        # 将查询文本向量化
        query_vector = EmbeddingModel.get_embedding(query)
        # 计算查询向量与每个文档向量的相似度
        similarities  = [self.get_similarity(query_vector, vector) for vector in self.vectors]
        # 获取相似度最高的k个文档索引
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        return [self.document[i] for i in top_k_indices]


