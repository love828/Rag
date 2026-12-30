# -*- coding: utf-8 -*-
"""
最简 RAG（给初学者看的主干流程）：
读取文档 -> 切块 -> 向量化 -> 存盘/读取 -> 检索 -> DeepSeek 生成回答

AutoDL 运行前：
    pip install sentence-transformers openai PyPDF2
    export DEEPSEEK_API_KEY=sk-xxxx
把 .txt/.md/.pdf 文档放到 ./docs 下，然后：python rag_simple.py
"""
import os
import json

# 必须在导入 sentence_transformers 之前设置，国内走 hf-mirror 下载模型
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# ==================== 配置 ====================
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"    # 最大输入 512 token
LLM_MODEL = "deepseek-flash"              # 可选 "deepseek-flash"（快）或 "deepseek-v4-pro"（更强）
API_KEY = os.getenv("DEEPSEEK_API_KEY", "")   # 通过环境变量传入，勿硬编码
BASE_URL = "https://api.deepseek.com"
DOC_DIR = "./docs"                        # 文档目录
STORE_DIR = "/root/autodl-tmp/storge"     # 向量库保存目录
CHUNK_SIZE = 500                          # 每块最多 500 token（留 12 个余量给 [CLS]/[SEP]）
OVERLAP = 100                             # 相邻块重叠的字符数
TOP_K = 3                                 # 检索返回块数


# ==================== 1. 读取文档 ====================
def read_file(path):
    if path.lower().endswith(".pdf"):
        import PyPDF2
        with open(path, "rb") as f:
            return "\n".join(p.extract_text() or "" for p in PyPDF2.PdfReader(f).pages)
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_docs(dir_path):
    docs = []
    for name in sorted(os.listdir(dir_path)):
        if name.lower().endswith((".txt", ".md", ".pdf")):
            print("读取文档:", name)
            docs.append(read_file(os.path.join(dir_path, name)))
    return docs


# ==================== 2. 切块（来自 code1.py 的 get_chunk） ====================
def get_chunk(text, tokenizer, max_len=CHUNK_SIZE, overlap=OVERLAP):
    """按行累加，超过 max_len 就切一块；下一块开头带上上一块末尾 overlap 个字符"""
    chunks, cur = [], ""
    for line in text.split("\n"):
        line = line.replace(" ", "")
        n_cur = len(tokenizer.encode(cur, add_special_tokens=False))
        n_line = len(tokenizer.encode(line, add_special_tokens=False))
        if n_cur + n_line <= max_len:
            cur += line + "\n"
        else:
            chunks.append(cur)
            cur = cur[-overlap:] + line
    if cur:
        chunks.append(cur)
    return chunks


# ==================== 3. 向量化（来自 code.py 的 LocalEmbeddings） ====================
def embed(model, texts):
    """本地模型批量编码，normalize 后向量长度为 1，余弦相似度 = 点积"""
    return model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)


# ==================== 4. 建库 / 加载（来自 code2.py 的 VectorStore） ====================
def build_index(docs, model):
    chunks = []
    for doc in docs:
        chunks.extend(get_chunk(doc, model.tokenizer))
    vectors = embed(model, chunks)
    os.makedirs(STORE_DIR, exist_ok=True)
    np.save(os.path.join(STORE_DIR, "vector.npy"), vectors)
    # 文件名与 rag_pipeline.py 保持一致（document.json），两个脚本可以共用同一个向量库
    with open(os.path.join(STORE_DIR, "document.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    return chunks, vectors


def load_index():
    vectors = np.load(os.path.join(STORE_DIR, "vector.npy"))
    with open(os.path.join(STORE_DIR, "document.json"), encoding="utf-8") as f:
        chunks = json.load(f)
    return chunks, vectors


# ==================== 5. 检索 ====================
def retrieve(question, model, chunks, vectors, k=TOP_K):
    # bge 官方建议：query 加指令前缀，文档侧不加
    # normalize_embeddings=True 把向量归一化为单位长度，所以点积 = 余弦相似度：
    # cos(a,b) = a·b / (|a|*|b|)，当 |a|=|b|=1 时分母为 1，直接点积即可
    # 注意：新版 sentence-transformers 对单条裸字符串 encode 会报 tokenizer TypeError，
    # 统一用长度为 1 的列表传入（和建库时批量编码的用法一致）
    q_vec = model.encode(["为这个句子生成表示以用于检索相关文章：" + question],
                         normalize_embeddings=True)[0]
    scores = vectors @ q_vec              # 已归一化，点积 = 余弦相似度
    top = np.argsort(scores)[-k:][::-1]   # 取相似度最高的 k 个
    return [chunks[i] for i in top]


# ==================== 6. 生成回答（提示词来自 code3.py） ====================
PROMPT = """
下面有一个或许与这个问题相关的参考段落，若你觉得参考段落能和问题相关，则先总结该参考段落内容。
若你觉得参考段落和问题无关，则使用你自己的原始知识来回答用户问题，并且总是使用中文来回答
问题：{question}
可参考的上下文：
...
{context}
有用的回答
"""


def chat(client, question, context):
    prompt = PROMPT.format(question=question, context=context)
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


# ==================== 7. 主流程 ====================
def main():
    model = SentenceTransformer(EMBED_MODEL)          # 有 GPU 自动用 GPU
    # Accept-Encoding: identity 让服务端返回不压缩的响应，绕开 httpx 解压库(zstd/brotli)版本不兼容
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL,
                    default_headers={"Accept-Encoding": "identity"})

    # 有向量库就直接加载，没有就现场建（建库只需一次）
    if os.path.exists(os.path.join(STORE_DIR, "vector.npy")) and os.path.exists(os.path.join(STORE_DIR, "document.json")):
        chunks, vectors = load_index()
        print(f"已加载向量库，共 {len(chunks)} 块")
    else:
        chunks, vectors = build_index(load_docs(DOC_DIR), model)
        print(f"建库完成，共 {len(chunks)} 块")

    # 交互式问答
    while True:
        question = input("\n用户：").strip()
        if question in ("exit", "quit"):
            break
        if not question:
            continue
        context = "\n---\n".join(retrieve(question, model, chunks, vectors))
        print("助手：", chat(client, question, context))


if __name__ == "__main__":
    main()
