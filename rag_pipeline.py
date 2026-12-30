# -*- coding: utf-8 -*-
"""
完整的 RAG 流程（由 code.py / code1.py / code2.py / code3.py 串联而成）
流程：加载文档 -> 文本切分 -> 向量化 -> 向量库持久化/加载 -> 相似度检索 -> 大模型生成回答

=== AutoDL 运行前准备 ===
1. 安装依赖（torch 一般 AutoDL 镜像已自带 CUDA 版，不用重装）：
       pip install sentence-transformers openai PyPDF2
2. 国内下载 HuggingFace 模型可能超时，代码里已默认设置镜像 HF_ENDPOINT=https://hf-mirror.com
3. DeepSeek Key 建议用环境变量传入：
       export DEEPSEEK_API_KEY=sk-xxxx
4. 把要入库的文档（.txt / .md / .pdf）放到 ./docs 目录下
5. 直接运行：python rag_pipeline.py
"""
import os
import json
import numpy as np
from openai import OpenAI
from typing import List, Optional

# 国内网络优先走 hf-mirror 下载模型（必须在导入 sentence_transformers 之前设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ==================== 第 0 步：全局配置 ====================
EMBEDDING_MODEL_PATH = "BAAI/bge-small-zh-v1.5"   # embedding 模型（首次运行会自动下载）
LLM_MODEL_NAME = "deepseek-flash"                 # 可选 "deepseek-flash"（快）或 "deepseek-v4-pro"（更强）
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")   # 通过环境变量传入，勿硬编码
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
STORE_PATH = "/root/autodl-tmp/storge"   # 向量库保存目录（放数据盘，实例释放不丢失）
DOC_PATH = "./docs"            # 待入库文档目录（支持 .txt / .md / .pdf）
CHUNK_SIZE = 500               # 单个文本块最大 token 数；bge-small-zh-v1.5 最大输入 512 token
                               # （含 [CLS]/[SEP] 2 个特殊 token），用模型自身 tokenizer 精确计数，留 ~10 token 余量
COVER_CONTENT = 100            # 相邻文本块的重叠长度
TOP_K = 3                      # 检索返回的文本块数量
# bge 中文模型官方建议：检索时给 query 加指令前缀，文档侧不加
BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

# 根据是否有 GPU 选择运行设备
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"


# ==================== 第 1 步：文档加载 ====================
def load_document(file_path: str) -> str:
    """读取单个文件内容，支持 .txt / .md / .pdf"""
    ext = os.path.splitext(file_path)[1].lower()
    if ext in (".txt", ".md"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    if ext == ".pdf":
        import PyPDF2
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            return "\n".join((page.extract_text() or "") for page in reader.pages)
    raise ValueError(f"不支持的文件类型: {ext}")


def load_documents(dir_path: str) -> List[str]:
    """读取目录下所有支持的文档，返回文档内容列表"""
    docs = []
    for name in sorted(os.listdir(dir_path)):
        p = os.path.join(dir_path, name)
        if os.path.isfile(p) and os.path.splitext(name)[1].lower() in (".txt", ".md", ".pdf"):
            print(f"读取文档: {name}")
            docs.append(load_document(p))
    return docs


# ==================== 第 2 步：文本切分（来自 code1.py） ====================
def get_chunk(text: str, tokenizer=None,
              max_token_len: int = CHUNK_SIZE, cover_content: int = COVER_CONTENT) -> List[str]:
    """
    滑动窗口切分长文本（原 code1.py 的 get_chunk，去掉了没用到的 cls 参数）
    :param text: 原始文本
    :param tokenizer: 用来数 token 的分词器，传 embedding 模型自己的 tokenizer（如 embed_model.model.tokenizer），
                      这样计数的 token 数与模型 512 的输入上限完全一致；为 None 时按字符数近似
    :param max_token_len: 单个 chunk 的最大 token 数
    :param cover_content: 相邻 chunk 的重叠长度，保证跨块的上下文连贯
    :return: chunk 列表
    """
    def count_tokens(s: str) -> int:
        """统计文本的 token 数"""
        if tokenizer is None:
            return len(s)
        # add_special_tokens=False：不把 [CLS]/[SEP] 算进来
        return len(tokenizer.encode(s, add_special_tokens=False))

    chunk_text = []
    curr_len = 0
    curr_chunk = ""

    lines = text.split("\n")
    for line in lines:
        line = line.replace(" ", "")          # 沿用原代码：去掉空格，节省 token
        line_len = count_tokens(line)
        if line_len > max_token_len:
            print("warning line_len=", line_len)
        if curr_len + line_len <= max_token_len:
            curr_chunk += line + "\n"
            curr_len += line_len + 1
        else:
            chunk_text.append(curr_chunk)
            curr_chunk = curr_chunk[-cover_content:] + line   # 保留上一块末尾 overlap 内容
            curr_len = line_len + cover_content

    if curr_chunk:
        chunk_text.append(curr_chunk)
    return chunk_text


# ==================== 第 3 步：Embedding 模型（来自 code.py） ====================
class BaseEmbeddings:
    """embedding 基类"""
    def __init__(self, path: str, is_api: bool) -> None:
        self.path = path
        self.is_api = is_api

    def get_embedding(self, text: str, model: str) -> List[float]:
        """抽象方法：获取文本的向量表示，子类实现"""
        raise NotImplementedError

    @classmethod
    def cosine_similarity(cls, vector1: List[float], vector2: List[float]) -> float:
        """计算两个向量的余弦相似度，范围 [-1, 1]，越接近 1 越相似"""
        dot_product = np.dot(vector1, vector2)
        magnitude = np.linalg.norm(vector1) * np.linalg.norm(vector2)
        if not magnitude:
            return 0
        return dot_product / magnitude


class LocalEmbeddings(BaseEmbeddings):
    """本地 embedding 实现（基于 sentence-transformers）"""
    def __init__(self, path: str, device: Optional[str] = None) -> None:
        """
        :param path: 本地模型路径；也可以直接写 HuggingFace 模型名（首次运行自动下载），
                     例如 "BAAI/bge-small-zh-v1.5"
        :param device: 运行设备，"cpu" 或 "cuda"
        """
        super().__init__(path=path, is_api=False)
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(path, device=device)

    def get_embedding(self, text: str, model: Optional[str] = None) -> List[float]:
        """获取单条文本的向量表示"""
        # 注意：新版 sentence-transformers 对单条裸字符串 encode 会报 tokenizer TypeError，
        # 统一用长度为 1 的列表传入（和批量编码的用法一致）
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()

    def get_embeddings(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """批量获取文本的向量表示，比逐条调用快很多"""
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return embeddings.tolist()


# ==================== 第 4 步：向量库（来自 code2.py） ====================
class VectorStore:
    def __init__(self, document: Optional[List[str]] = None) -> None:
        """
        :param document: 文档（chunk）列表，默认为空
        """
        self.document = document if document is not None else []   # 文本块内容
        self.vectors: List[List[float]] = []                        # 文本块对应的向量

    def get_vector(self, EmbeddingModel: BaseEmbeddings) -> List[List[float]]:
        """用传入的 embedding 模型把所有文档向量化"""
        # 原代码是逐条 get_embedding，本地模型支持批量编码后快很多，这里优先走批量
        if isinstance(EmbeddingModel, LocalEmbeddings):
            self.vectors = EmbeddingModel.get_embeddings(self.document)
        else:
            self.vectors = [EmbeddingModel.get_embedding(doc) for doc in self.document]
        return self.vectors

    def persist(self, path: str = "storge") -> None:
        """把文档和向量持久化到本地目录，方便下次直接加载"""
        os.makedirs(path, exist_ok=True)
        np.save(os.path.join(path, "vector.npy"), np.array(self.vectors))
        # 原代码按行写 document.txt，但 chunk 本身带换行，读回来会被拆碎，这里改用 JSON 保存
        with open(os.path.join(path, "document.json"), "w", encoding="utf-8") as f:
            json.dump(self.document, f, ensure_ascii=False)

    def load_vector(self, path: str = "storge") -> None:
        """从本地加载之前保存的文档和向量（原代码方法名 load_vetor 拼写错误，已修正）"""
        self.vectors = np.load(os.path.join(path, "vector.npy")).tolist()
        with open(os.path.join(path, "document.json"), "r", encoding="utf-8") as f:
            self.document = json.load(f)

    @staticmethod
    def get_similarity(vector1: List[float], vector2: List[float]) -> float:
        """计算两个向量的余弦相似度（原代码这里少了个右括号，是语法错误）"""
        dot_product = np.dot(vector1, vector2)
        magnitude = np.linalg.norm(vector1) * np.linalg.norm(vector2)
        if not magnitude:
            return 0
        return dot_product / magnitude

    def query(self, query: str, EmbeddingModel: BaseEmbeddings, k: int = 1) -> List[str]:
        """
        根据查询文本检索最相关的文档片段
        :param query: 查询文本（已向量化前的文本）
        :param EmbeddingModel: 用于查询向量化的 embedding 模型
        :param k: 返回最相似的文档数量
        :return: 最相似的 k 个文档片段列表（原代码返回类型标注写成了 List[float]，已修正）
        """
        query_vector = EmbeddingModel.get_embedding(query)
        similarities = [self.get_similarity(query_vector, vector) for vector in self.vectors]
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        return [self.document[i] for i in top_k_indices]


# ==================== 第 5 步：大模型生成（来自 code3.py） ====================
PROMPT_TEMPLATE = dict(
    deepseek_v4_flash_prompt_template="""
    下面有一个或许与这个问题相关的参考段落，若你觉得参考段落能和问题相关，则先总结该参考段落内容。
    若你觉得参考段落和问题无关，则使用你自己的原始知识来回答用户问题，并且总是使用中文来回答
    问题：{question}
    可参考的上下文：
    ...
    {context}
    有用的回答
    """
)


class BaseModel:
    """基础模型类，作为所有模型的基类"""
    def __init__(self, path: str = "") -> None:
        self.path = path

    def chat(self, prompt: str, history: List[dict], content: str) -> str:
        """生成回答的抽象方法"""
        pass

    def load_model(self):
        """加载模型的方法，通常用于本地模型（原代码方法名 load_mode 拼写错误，已修正）"""
        pass


class DEEPSEEKV4Flash(BaseModel):
    """DeepSeek API 调用实现"""
    def __init__(self, api_key: str = DEEPSEEK_API_KEY, base_url: str = DEEPSEEK_BASE_URL) -> None:
        super().__init__()
        # Accept-Encoding: identity 让服务端返回不压缩的响应，绕开 httpx 解压库(zstd/brotli)版本不兼容
        self.client = OpenAI(api_key=api_key, base_url=base_url,
                             default_headers={"Accept-Encoding": "identity"})

    def chat(self, prompt: str, history: List[dict] = [], content: str = "") -> str:
        """
        使用 DeepSeek 生成回答
        :param prompt: 用户的提问内容
        :param history: 之前的对话历史
        :param content: 检索得到的可参考上下文
        :return: 模型生成的回答
        """
        # 把问题和上下文拼进提示词模板
        full_prompt = PROMPT_TEMPLATE["deepseek_v4_flash_prompt_template"].format(
            question=prompt, context=content
        )
        messages = list(history) + [{"role": "user", "content": full_prompt}]
        response = self.client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=messages,
        )
        return response.choices[0].message.content


# ==================== 第 6 步：串联完整 RAG 流程 ====================
class RAG:
    """把 文档加载 -> 切分 -> 向量化 -> 检索 -> 生成 串成一个完整流程"""
    def __init__(self, embed_model: BaseEmbeddings, llm: BaseModel,
                 store_path: str = STORE_PATH, top_k: int = TOP_K) -> None:
        self.embed_model = embed_model
        self.llm = llm
        self.store_path = store_path
        self.top_k = top_k
        self.vector_store = VectorStore()

    def build_knowledge_base(self, dir_path: str) -> None:
        """建库：读取文档 -> 切分 -> 向量化 -> 持久化"""
        docs = load_documents(dir_path)
        if not docs:
            raise FileNotFoundError(f"目录 {dir_path} 下没有找到 .txt / .md / .pdf 文档")
        chunks = []
        # 用 embedding 模型自带的 tokenizer 来数 token，保证与模型 512 输入上限完全对齐
        tokenizer = self.embed_model.model.tokenizer if isinstance(self.embed_model, LocalEmbeddings) else None
        for doc in docs:
            chunks.extend(get_chunk(doc, tokenizer=tokenizer))
        print(f"共生成 {len(chunks)} 个文本块")
        self.vector_store = VectorStore(chunks)
        self.vector_store.get_vector(self.embed_model)     # 向量化
        self.vector_store.persist(self.store_path)         # 持久化
        print(f"向量库已保存到 {os.path.abspath(self.store_path)}")

    def load_knowledge_base(self) -> None:
        """直接从磁盘加载已有向量库，跳过建库"""
        self.vector_store.load_vector(self.store_path)
        print(f"已从 {os.path.abspath(self.store_path)} 加载向量库，共 {len(self.vector_store.document)} 个文本块")

    def retrieve(self, question: str, k: Optional[int] = None) -> List[str]:
        """检索：把问题向量化后，在向量库里找最相似的 k 个文本块"""
        k = k or self.top_k
        # bge 中文模型检索时给 query 加指令前缀能提升命中率（文档侧不加）
        query_text = BGE_QUERY_INSTRUCTION + question
        return self.vector_store.query(query_text, self.embed_model, k=k)

    def answer(self, question: str, history: Optional[List[dict]] = None, k: Optional[int] = None) -> str:
        """完整问答：检索 -> 拼接上下文 -> 调用大模型生成回答"""
        chunks = self.retrieve(question, k)
        context = "\n---\n".join(chunks)
        return self.llm.chat(prompt=question, history=history or [], content=context)


# ==================== 第 7 步：主流程入口 ====================
def main():
    # 1) 加载 embedding 模型 BAAI/bge-small-zh-v1.5
    print(f"加载 embedding 模型: {EMBEDDING_MODEL_PATH}（设备: {DEVICE}）")
    embed_model = LocalEmbeddings(EMBEDDING_MODEL_PATH, device=DEVICE)

    # 2) 初始化 DeepSeek 大模型
    llm = DEEPSEEKV4Flash()

    # 3) 创建 RAG 流程
    rag = RAG(embed_model, llm, store_path=STORE_PATH, top_k=TOP_K)

    # 4) 有向量库就加载，没有就现场建库（建库只需要做一次）
    if os.path.exists(os.path.join(STORE_PATH, "vector.npy")):
        rag.load_knowledge_base()
    else:
        rag.build_knowledge_base(DOC_PATH)

    # 5) 交互式问答
    history = []
    print("\n输入问题进行提问（输入 exit 退出）")
    while True:
        question = input("\n用户：").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break
        answer = rag.answer(question, history=history)
        print(f"助手：{answer}")
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
