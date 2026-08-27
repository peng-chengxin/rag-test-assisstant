# RAG检索系统自动化测试框架

![CI](https://github.com/peng-chengxin/rag-test-assistant/actions/workflows/ci.yml/badge.svg)

基于 RAG（检索增强生成）架构的自动化测试框架，针对大模型应用常见的"检索不准、LLM幻觉"等质量问题，设计并实现了"检索层→生成层→端到端"三层测试方案。

## 测试分层架构

| 层级 | 测试目标 | 用例数 | 运行方式 |
|:---|:---|:---|:---|
| 环境检查 | Python版本、依赖库、路径权限 | 7项 | 每次必跑 |
| 检索层 | 向量召回精度、Top-K相关性、距离阈值 | 12项 | `pytest -m slow` |
| 生成层 | LLM回答相关性、关键词命中、幻觉检测 | 6项 | 需配置API Key |
| 端到端 | 检索→生成全链路稳定性 | 7项 | 需配置API Key |
| 负向测试 | 空Collection、不存在Collection、空字符串 | 3项 | `pytest -m slow` |

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行轻量测试（无需下载模型，约30秒）
pytest -m "not slow and not llm and not integration"

# 3. 运行完整测试（包含检索层，首次需下载1GB模型）
pytest
```

---

## 功能特性

- 本地知识库构建：通过 `build_knowledge.py` 把示例知识写入 ChromaDB；
- 语义检索：利用 `sentence-transformers` 对用户问题做向量相似度检索；
- Prompt 组装：自动组织可用于 LLM 的标准参考信息与用户问题；
- 结构化 JSON 输出：将问题与上下文输出为 JSON，便于下游系统消费；
- 多 LLM 供应商支持：支持 SiliconFlow、智谱、OpenAI、DeepSeek、通义千问；
- 本地开发友好：可无需 API Key 仅进行知识检索和 Prompt 生成；
- 测试覆盖：包含基础检查、检索验证、生成验证和端到端验证。

---

## 仓库结构

```text
rag_test_assistant/
├── README.md                     # 项目说明文档
├── requirements.txt              # Python 依赖
├── pytest.ini                    # Pytest 配置
├── conftest.py                   # 测试公共配置
├── build_knowledge.py            # 构建/写入知识库
├── src/
│   ├── __init__.py               # 包入口
│   ├── json_utils.py             # JSON 相关工具
│   ├── query_rag.py              # 仅检索 + Prompt/JSON 输出
│   └── rag_with_llm.py           # 检索 + LLM 生成回答
├── tests/
│   ├── test_rag.py               # RAG 系统完整测试
│   ├── test_data.py              # 数据初始化与检索测试
│   ├── test_json_utils.py        # JSON 工具测试
│   └── test_query_rag.py         # 查询功能测试
├── test_knowledge_db/            # ChromaDB 持久化知识库目录
├── chroma_db_test/               # 额外的 ChromaDB 目录
├── data/                         # 数据目录
├── docs/                         # 文档目录
└── .env.example                  # 可选环境变量示例（如果存在）
```

> 说明：本项目是一个本地原型项目，默认内置了一批测试知识，可以直接用于演示和开发调试。实际生产环境中应替换为业务文档、标准、规范或私有知识内容。

---

## 环境要求

- Python 3.8+
- 可访问 Hugging Face / 镜像站（默认使用 `https://hf-mirror.com`）
- 可选：LLM API Key（如果需要调用大模型回答）
- 建议：8GB 以上内存，至少具备可运行 `sentence-transformers` 的环境

---

## 快速开始

### 1）创建虚拟环境

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS：

```bash
source .venv/bin/activate
```

### 2）安装依赖

```bash
pip install -r requirements.txt
```

首次运行时会自动拉取 embedding 模型 `BAAI/bge-large-zh-v1.5`，模型大小约 1GB 左右，首次加载可能需要一些时间。

---

## 配置说明

项目支持通过环境变量或 `.env` 文件配置。推荐在项目根目录创建 `.env` 文件：

```env
HF_ENDPOINT=https://hf-mirror.com
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=your_key_here
DEEPSEEK_MODEL=deepseek-chat
CHROMA_PATH=./test_knowledge_db
EMBEDDING_MODEL=BAAI/bge-large-zh-v1.5
TOP_K=3
```

### 可配参数

| 变量名 | 说明 | 默认值 |
|---|---|---|
| `HF_ENDPOINT` | HuggingFace 镜像地址 | `https://hf-mirror.com` |
| `LLM_PROVIDER` | LLM 提供商 | `deepseek` |
| `SILICONFLOW_API_KEY` | SiliconFlow Key | 空 |
| `SILICONFLOW_MODEL` | SiliconFlow 模型 | `Qwen/Qwen2.5-7B-Instruct` |
| `ZHIPU_API_KEY` | 智谱 Key | 空 |
| `ZHIPU_MODEL` | 智谱模型 | `glm-4-flash` |
| `OPENAI_API_KEY` | OpenAI Key | 空 |
| `OPENAI_MODEL` | OpenAI 模型 | `gpt-4o` |
| `DEEPSEEK_API_KEY` | DeepSeek Key | 空 |
| `DEEPSEEK_MODEL` | DeepSeek 模型 | `deepseek-chat` |
| `TONGYI_API_KEY` | 通义千问 Key | 空 |
| `TONGYI_MODEL` | 通义千问模型 | `qwen-turbo` |
| `CHROMA_PATH` | ChromaDB 路径 | `./test_knowledge_db` |
| `EMBEDDING_MODEL` | embedding 模型 | `BAAI/bge-large-zh-v1.5` |
| `TOP_K` | 检索返回数量 | `3` |

### 说明

- 如果只需要检索，不需要调用大模型，`LLM_PROVIDER` 和 API Key 可以不配置；
- 如果需要生成回答，需要设置对应 LLM 的 `API_KEY`，且确保网络可访问该服务；
- 如果需要切换到其他嵌入模型，可以直接设置 `EMBEDDING_MODEL`。

---

## 使用方式

### 方式一：仅检索知识 + 生成 Prompt

适用于：

- 查看检索结果；
- 调试知识库；
- 想拿到可直接喂给 LLM 的 Prompt；
- 不依赖第三方 API 的场景。

运行：

```bash
python src/query_rag.py
```

执行后，会：

1. 读取用户输入；
2. 调用 ChromaDB 做语义检索；
3. 展示 Top-K 相关文档；
4. 生成结构化 JSON；
5. 输出最终可用于 LLM 的 Prompt。

### 方式二：检索 + LLM 回答

适用于：

- 真实问答场景；
- 在本地验证 RAG 效果；
- 与外部 LLM 服务打通。

提前确认已经配置好 API Key，然后运行：

```bash
python src/rag_with_llm.py
```

程序会：

1. 读取用户问题；
2. 检索知识库；
3. 把参考文档拼接成 prompt；
4. 调用选定的 LLM；
5. 最终输出中文回答。

### 方式三：构建知识库

先把知识写入 ChromaDB：

```bash
python build_knowledge.py
```

这一步会生成或更新 `./test_knowledge_db` 下的向量库，默认预置了一批测试知识内容，适合作为原型演示。

---

## 典型工作流

推荐流程如下：

```text
1. 修改 build_knowledge.py 中的知识内容
2. 执行 python build_knowledge.py
3. 执行 python src/query_rag.py
4. 如果需要真实回答，再配置 API Key
5. 执行 python src/rag_with_llm.py
```

---

## 运行测试

### 运行全部测试

```bash
pytest
```

### 仅运行本项目测试目录

```bash
pytest tests/
```

### 运行单个测试文件

```bash
pytest tests/test_query_rag.py
```

### 生成覆盖率报告

```bash
# 终端覆盖率摘要（默认已配置）
pytest

# 生成 HTML 报告
pytest --cov-report=html
```

报告输出在 `htmlcov/index.html`，可在浏览器中打开查看。

当前轻量测试（跳过 slow/llm/integration）覆盖率约为 **34%**；`api_server.py`、`mock_llm_server.py` 等服务端模块尚未被现有测试覆盖。

说明：

- 不依赖 LLM Key 的用例可以直接执行；
- 依赖模型或 API 的部分在未配置 Key 时通常会被跳过或给出失败提示；
- 这是一个原型项目，测试主要用于验证检索逻辑和基础流程。

---

## 主要技术栈

- [ChromaDB](https://www.trychroma.com/)：向量数据库
- [Sentence-Transformers](https://www.sbert.net/)：中文 embedding 模型
- [python-dotenv](https://saurabh-kumar.com/python-dotenv/)：环境变量加载
- [Pytest](https://docs.pytest.org/)：自动化测试框架
- [Requests](https://requests.readthedocs.io/)：HTTP 请求库

---

## 常见问题

### 1. 下载 embedding 模型很慢

这是正常现象。建议：

- 配置 `HF_ENDPOINT` 使用镜像站；
- 确保网络可访问 Hugging Face；
- 首次加载时可能需要几分钟。

### 2. 运行 `rag_with_llm.py` 报错未配置 API Key

这是因为未设置对应的环境变量。请在 `.env` 文件中写入配置，例如：

```env
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=your_key
```

### 3. 没有检索结果

可能原因：

- 知识库尚未构建；
- `test_knowledge_db` 目录为空；
- 语义检索的文本不匹配知识内容。

解决方式：

```bash
python build_knowledge.py
```

然后重新提问。

### 4. 需要替换成自己的业务知识

项目当前内置的是示例测试知识。生产场景建议：

- 把 `build_knowledge.py` 中的示例文档替换为真实规范或知识库内容；
- 对文档进行清洗与分块；
- 持续维护 `test_knowledge_db`。

---

## 备注

- 当前项目更偏向“本地 RAG 原型”，适合实验和学习；
- 代码中默认了中文测试相关场景，例如接口测试、边界值测试、性能测试等；
- 如果需要更适合企业场景，建议进一步扩展：
  - 更稳定的文档分块逻辑；
  - 多知识源接入；
  - 更严格的权限和审计；
  - 更完善的缓存与重试机制；
  - 可视化查询和结果评估。

---

## 结论

这个项目提供了一套简单但完整的 RAG 本地开发模板：

- 知识入库；
- 标准化检索；
- Prompt 组装；
- LLM 回答；
- 自动化测试验证。

适合用于学习、原型验证和内部知识问答工具快速落地。
