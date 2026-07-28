# rag-test-assistant

一个基于 RAG（检索增强生成）的软件测试知识助手，使用 ChromaDB 作为向量数据库，支持本地 Embedding 检索与多家 LLM 生成回答。

## 功能特性

- **本地知识库构建**：使用 `build_knowledge.py` 将测试知识写入 ChromaDB 向量库。
- **向量检索**：基于 `sentence-transformers` 对问题进行语义检索，返回最相关的测试知识片段。
- **Prompt 构建**：自动拼接检索上下文与系统提示词，输出可直接喂给 LLM 的标准 Prompt。
- **LLM 多供应商支持**：支持 SiliconFlow、智谱、OpenAI、DeepSeek、通义千问等 API。
- **JSON 输出**：将用户输入、检索上下文与元数据导出为结构化 JSON，便于下游系统解析。
- **测试套件**：包含环境检查、检索层、生成层、端到端与负向测试。

## 项目结构
```
rag-test-assistant/
├── build_knowledge.py          # 构建本地测试知识库
├── requirements.txt            # Python 依赖
├── src/
│   ├── query_rag.py            # 仅检索 + Prompt/JSON 输出（无需 LLM API Key）
│   ├── rag_with_llm.py         # 检索 + LLM 生成回答
│   └── json_utils.py           # JSON 序列化工具函数
├── tests/
│   ├── test_rag.py             # RAG 系统完整测试套件
│   ├── test_date.py            # 测试数据与知识库初始化
│   └── test_lianxi.py          # Pytest 练习用例
└── test_knowledge_db/          # ChromaDB 本地持久化目录
```

## 环境要求

- Python >= 3.8
- 网络可访问 HuggingFace 镜像（默认 `https://hf-mirror.com`）
- （可选）LLM 供应商 API Key

## 安装

1. 克隆仓库后进入项目目录：

```bash
pip install -r requirements.txt
```

首次运行会自动下载 Embedding 模型 `all-MiniLM-L6-v2`，可通过环境变量 `HF_ENDPOINT` 切换镜像源。

## 配置

通过环境变量或项目根目录的 `.env` 文件配置：

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `HF_ENDPOINT` | HuggingFace 镜像地址 | `https://hf-mirror.com` |
| `LLM_PROVIDER` | LLM 供应商 | `siliconflow` |
| `SILICONFLOW_API_KEY` | SiliconFlow API Key | - |
| `ZHIPU_API_KEY` | 智谱 API Key | - |
| `OPENAI_API_KEY` | OpenAI API Key | - |
| `DEEPSEEK_API_KEY` | DeepSeek API Key | - |
| `TONGYI_API_KEY` | 通义千问 API Key | - |
| `CHROMA_PATH` | ChromaDB 持久化路径 | `./test_knowledge_db` |
| `EMBEDDING_MODEL` | Embedding 模型名 | `all-MiniLM-L6-v2` |
| `TOP_K` | 检索返回片段数量 | `3` |

示例 `.env`：

```env
SILICONFLOW_API_KEY=your-key-here
LLM_PROVIDER=siliconflow
```

## 使用

### 1. 构建知识库

```bash
python build_knowledge.py
```

运行后会将 `build_knowledge.py` 中预置的测试知识写入 `./test_knowledge_db`。

### 2. 仅检索 + 生成 Prompt

适合只想看检索结果和 Prompt，不调用 LLM 的场景：

```bash
python src/query_rag.py
```

输入问题后，终端会输出：
- 检索到的 Top-2 知识片段与相似度
- 结构化 JSON
- 可直接给 LLM 使用的完整 Prompt

### 3. 检索 + LLM 生成回答

需要先配置对应供应商的 API Key：

```bash
python src/rag_with_llm.py
```

输入问题后，助手会：
1. 从 ChromaDB 检索相关知识
2. 调用 LLM 生成中文回答
3. 在终端展示结果

## 运行测试

### Pytest 测试

```bash
pytest tests/
```

### RAG 系统完整测试套件

```bash
python tests/test_rag.py
```

该脚本会依次执行：
1. 环境检查
2. 检索层测试
3. 生成层测试（需要 LLM API Key）
4. 端到端测试（需要 LLM API Key）
5. 负向测试

> 若未配置 LLM API Key，生成层与端到端测试会自动跳过。

## 主要技术栈

- [ChromaDB](https://www.trychroma.com/) — 向量数据库
- [Sentence-Transformers](https://www.sbert.net/) — Embedding 模型
- [Requests](https://requests.readthedocs.io/) — HTTP 请求
- [Pytest](https://docs.pytest.org/) — 测试框架
- [python-dotenv](https://saurabh-kumar.com/python-dotenv/) — 环境变量管理
