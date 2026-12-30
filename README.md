# RAG 知识库问答（bge-small-zh-v1.5 + DeepSeek）

一个面向初学者、可在 AutoDL 上直接运行的完整 RAG（检索增强生成）示例：

```
读取文档 → 文本切块 → 向量化(BAAI/bge-small-zh-v1.5) → 存盘/读取向量库 → 向量检索 → DeepSeek 生成回答
```

## 目录结构

```
Rag/
├── rag_simple.py        # ★ 最简版（推荐初学者用）：线性 7 步，约 150 行
├── rag_pipeline.py      # 完整工程版：BaseEmbeddings / VectorStore / BaseModel / RAG 类
├── code.py              # 原始代码：embedding 基类 + LocalEmbeddings
├── code1.py             # 原始代码：文本切块 get_chunk
├── code2.py             # 原始代码：VectorStore 向量库
├── code3.py             # 原始代码：DeepSeek 提示词模板 + 大模型调用
├── docs/                # 示例文档（虚构测试数据）
│   ├── 星云智能助手产品手册.md
│   ├── 常见问题FAQ.txt
│   └── 团队使用规范.txt
└── README.md
```

两个脚本共用同一个向量库目录（`/root/autodl-tmp/storge`），跑哪个都行，结果一致。

## 关于 embedding 模型 `BAAI/bge-small-zh-v1.5`

- **来源**：北京智源人工智能研究院（BAAI）的 BGE（BAAI General Embedding）系列，中文 v1.5 版本，2023 年 9 月发布，MIT 协议，可直接商用
- **定位**：小而快的中文句向量模型。以 BERT 为骨干，取 `[CLS]` 位置的输出作为句向量（CLS pooling）
- **规格**：

| 项目 | 值 |
|---|---|
| 参数量 | 24M |
| 向量维度 | 512 |
| 最大输入长度 | 512 token（超出会被截断） |
| 模型权重大小 | 约 95MB |
| 输出 | 归一化前的 512 维向量，余弦相似度衡量语义相近程度 |

- **使用要点**：
  1. 检索时给 query 加指令前缀 `为这个句子生成表示以用于检索相关文章：`，文档侧不加（官方推荐，命中率略高）
  2. 向量用 `normalize_embeddings=True` 归一化后，点积即余弦相似度
  3. 最大输入 512 token，所以 `CHUNK_SIZE` 设为 500 留出 `[CLS]/[SEP]` 余量
  4. v1.5 相比 v1.0：短查询不加指令时的检索效果也有提升，且相似度分布更合理（相关/不相关区分度更好）
- **同系列可替换**：`bge-base-zh-v1.5`（102M，768 维）、`bge-large-zh-v1.5`（326M，1024 维，效果更好但更慢）；需要长文本或多语言可换 `BAAI/bge-m3`（支持 8192 token）

## 环境准备（AutoDL）

```bash
# 1. 安装依赖（torch 用镜像自带的 CUDA 版，不要重装）
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    "sentence-transformers==3.4.1" openai PyPDF2

# 2. 设置 DeepSeek Key（不设则用代码里的默认 key）
export DEEPSEEK_API_KEY=sk-xxxx

# 3. 准备文档：把 .txt / .md / .pdf 放到 ./docs 下
```

> 注意：不要用最新版 sentence-transformers（v6 系列）——与本环境的 transformers 5.x 存在
> tokenizer 兼容 bug（`TypeError: TextEncodeInput must be ...`），所以固定 `3.4.1`。

## 运行

```bash
python rag_simple.py        # 最简版
# 或
python rag_pipeline.py      # 完整工程版
```

- 首次运行：自动下载 `BAAI/bge-small-zh-v1.5`（已默认设置 `HF_ENDPOINT=https://hf-mirror.com` 国内镜像）→ 读取 `docs/` → 切块 → 向量化 → 存到 `/root/autodl-tmp/storge`
- 再次运行：直接加载向量库，不再重新编码
- 输入问题回车即可问答，输入 `exit` 或 `quit` 退出

## 配置项（两个文件顶部）

| 配置 | 默认值 | 说明 |
|---|---|---|
| `EMBED_MODEL` | `BAAI/bge-small-zh-v1.5` | embedding 模型，最大输入 512 token |
| `LLM_MODEL` | `deepseek-flash` | 可选 `deepseek-flash` / `deepseek-v4-pro` |
| `API_KEY` | 环境变量 `DEEPSEEK_API_KEY` | DeepSeek API Key |
| `BASE_URL` | `https://api.deepseek.com` | DeepSeek 接口地址 |
| `DOC_DIR` | `./docs` | 待入库文档目录 |
| `STORE_DIR` | `/root/autodl-tmp/storge` | 向量库保存目录（数据盘，实例释放不丢） |
| `CHUNK_SIZE` | `500` | 每块最大 token 数（512 上限留 12 给 `[CLS]/[SEP]`） |
| `OVERLAP` | `100` | 相邻块重叠字符数 |
| `TOP_K` | `3` | 检索返回的文本块数量 |

## 关键实现说明

- **切块计数**：直接用 bge 模型自己的 tokenizer（`model.tokenizer.encode(..., add_special_tokens=False)`）统计 token，与模型 512 输入上限完全对齐，不用 tiktoken
- **相似度**：`normalize_embeddings=True` 把向量归一化为单位长度，点积 = 余弦相似度：`scores = vectors @ q_vec`
- **查询前缀**：bge 中文模型官方建议检索时给 query 加 `"为这个句子生成表示以用于检索相关文章："`，文档侧不加
- **向量库文件**：`vector.npy`（向量）+ `document.json`（文本块），加载时两个文件需同时存在，否则自动重建
- **生成**：沿用原 `code3.py` 的提示词模板——与问题相关则总结参考段落，无关则用模型自身知识回答

## 测试问题

| 问题 | 期望答案里的关键细节 |
|---|---|
| 专业版和旗舰版有什么区别？ | 99 vs 299 元/月、10000 次 vs 不限、私有化部署、SLA 99.9% |
| 上传的文档会被用来训练模型吗？ | 不会，承诺不使用客户私有文档训练 |
| 使用 AI 工具处理数据前要做什么脱敏操作？ | 姓名换编号、手机号留后四位、金额按比例缩放 |
| 专业版多少钱？ | 99 元/人/月，年付 8 折 |
| 支持哪些平台？ | 网页、Windows、macOS、微信小程序；App 2026 Q2 |
| 忘记密码怎么办？ | 登录页「忘记密码」验证手机号/邮箱重置 |
| 有退款政策吗？ | 7 天内且 ≤10 次全额退款，超 7 天不退 |
| 哪些内容禁止上传 AI？ | 客户个人信息、合同原文、未公开财报、公司源代码 |
| 移动端 App 什么时候上线？ | 2026 年第二季度 |
| 今天的北京天气怎么样？（拒答题） | 库里没有，应说明无关后用自身知识回答 |

## 常见问题（踩坑记录）

| 现象 | 原因 | 解决 |
|---|---|---|
| `No matching distribution found for sentence-transformers` | 阿里云镜像无该包 | 换清华源 `-i https://pypi.tuna.tsinghua.edu.cn/simple`，或 `pip config set global.index-url ...` 永久换源 |
| `TypeError: process() takes no keyword arguments` | 响应解压库(zstd/brotli)版本不兼容 | 创建 `OpenAI` 客户端时加 `default_headers={"Accept-Encoding": "identity"}`（代码已加） |
| `The supported API model names are deepseek-flash, deepseek-v4-pro` | 模型名写错 | 用 `deepseek-flash` 或 `deepseek-v4-pro` |
| `TypeError: TextEncodeInput must be ...` | sentence-transformers 新版与 transformers 5.x 不兼容 | `pip install "sentence-transformers==3.4.1"` |
| `FileNotFoundError: chunks.json` / `document.json` | 两个脚本保存文件名不一致 | 已统一为 `document.json` |
| `429 Too Many Requests`（hf-mirror 警告） | 镜像限流 | 模型有本地缓存，可忽略 |
| 回答很笼统、没有文档细节 | 没检索到正确文本块 | 调大 `TOP_K`、减小 `CHUNK_SIZE`，检查 `docs/` 是否读到 |

## 原代码修正对照（相对 code.py ~ code3.py）

| 原代码 | 问题 | 修正 |
|---|---|---|
| `code2.py:66` `np.dot(vector1, vector2` | 少右括号，语法错误 | 补齐，并补 `import numpy as np` |
| `code2.py` `persist` 写 `document.txt` 按行读回 | chunk 含换行被拆碎 | 改用 `document.json` 保存文本块列表 |
| `code2.py` `get_vector` 逐条编码 | 慢 | 本地模型走批量 `get_embeddings` |
| `code1.py` `get_chunk(cls, ...)` | `cls` 未使用且无类包裹 | 改为普通函数，token 计数改用 bge 自己的 tokenizer |
| `code3.py` 缺导入 | 无法运行 | 补 `from openai import OpenAI`、`typing.List` |
| `code3.py` `history` 未使用 | 多轮上下文丢失 | 拼入 `messages`（rag_pipeline.py） |
| `load_vetor` / `load_mode` | 拼写错误 | 修正为 `load_vector` / `load_model` |
