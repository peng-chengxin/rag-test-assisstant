# rag-test-assistant

![CI](https://github.com/peng-chengxin/rag-test-assistant/actions/workflows/ci.yml/badge.svg)

一个基于 RAG（检索增强生成）的测试知识助手，使用 ChromaDB 作为向量数据库，支持本地 Embedding 检索与多家 LLM 生成回答。

## 功能特性

- **本地知识库构建**：使用 `build_knowledge.py` 将测试知识写入 ChromaDB 向量库（当前预置为示例数据，实际使用时替换为合规文档）。
- **向量检索**：基于 `sentence-transformers`（BAAI/bge-large-zh-v1.5）对问题进行语义检索，返回最相关的合规知识片段。
- **Prompt 构建**：自动拼接检索上下文与系统提示词，输出可直接喂给 LLM 的标准 Prompt。
- **LLM 多供应商支持**：支持 SiliconFlow、智谱、OpenAI、DeepSeek、通义千问等 API。
- **JSON 输出**：将用户输入、检索上下文与元数据导出为结构化 JSON，便于下游系统解析。
- **测试套件**：包含环境检查、检索层、生成层、端到端与负向测试。

## 项目结构
```
rag-test-assistant/
├── build_knowledge.py          # 构建本地测试知识库（示例数据）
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

首次运行会自动下载 Embedding 模型 `BAAI/bge-large-zh-v1.5`（约 1.2GB），可通过环境变量 `HF_ENDPOINT` 切换镜像源，也可通过 `EMBEDDING_MODEL` 指定其他 bge 模型。

## 配置

通过环境变量或项目根目录的 `.env` 文件配置：

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `HF_ENDPOINT` | HuggingFace 镜像地址 | `https://hf-mirror.com` |
| `LLM_PROVIDER` | LLM 供应商 | `deepseek` |
| `SILICONFLOW_API_KEY` | SiliconFlow API Key | - |
| `SILICONFLOW_MODEL` | SiliconFlow 模型 | `Qwen/Qwen2.5-7B-Instruct` |
| `ZHIPU_API_KEY` | 智谱 API Key | - |
| `ZHIPU_MODEL` | 智谱模型 | `glm-4-flash` |
| `OPENAI_API_KEY` | OpenAI API Key | - |
| `OPENAI_MODEL` | OpenAI 模型（英文监管文件推荐） | `gpt-4o` |
| `DEEPSEEK_API_KEY` | DeepSeek API Key | - |
| `DEEPSEEK_MODEL` | DeepSeek 模型（默认中文金融合规） | `deepseek-chat` |
| `TONGYI_API_KEY` | 通义千问 API Key | - |
| `TONGYI_MODEL` | 通义千问模型 | `qwen-turbo` |
| `CHROMA_PATH` | ChromaDB 持久化路径 | `./test_knowledge_db` |
| `EMBEDDING_MODEL` | Embedding 模型名 | `BAAI/bge-large-zh-v1.5` |
| `TOP_K` | 检索返回片段数量 | `3` |

示例 `.env`：

```env
DEEPSEEK_API_KEY=your-key-here
LLM_PROVIDER=deepseek
# 英文监管文件可切换为 openai/gpt-4o
# OPENAI_API_KEY=your-openai-key
# LLM_PROVIDER=openai
```

## 使用

### 1. 构建知识库

```bash
python build_knowledge.py
```

运行后会将 `build_knowledge.py` 中预置的示例知识写入 `./test_knowledge_db`。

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

本地运行 `pytest` 时：
- 不依赖 LLM API Key 的用例（环境检查、检索层、负向测试）会正常执行。
- 需要 LLM API Key 的用例（生成层、端到端）会在未配置 Key 时自动跳过。

### CI/CD

项目已接入 GitHub Actions。每次 `push` 到 `main` 分支或针对 `main` 的 `pull_request` 都会自动触发 CI，依次在多版本 Python（3.10 / 3.11 / 3.12）环境下安装依赖并运行 `pytest`。

CI 运行结果见仓库顶部的徽章，详细日志可在 **Actions** 标签页查看。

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
