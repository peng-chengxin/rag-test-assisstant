# JMeter 压力测试指南

本项目把 RAG 命令行脚本封装成了 HTTP 接口，方便使用 JMeter 进行压测。

## 1. 准备内容清单

| 项目 | 说明 |
|------|------|
| JMeter 5.x | 需要 Java 8+，[官方下载](https://jmeter.apache.org/download_jmeter.cgi) |
| HTTP 压测接口 | `src/api_server.py`（基于 Flask + waitress） |
| 测试数据 | `jmeter/questions.csv`（中文问题列表） |
| 测试计划 | `jmeter/rag_load_test.jmx`（检索链路） |
| 测试计划 | `jmeter/rag_load_test_ask_mock.jmx`（完整链路，LLM 已 Mock） |
| 知识库 | `./test_knowledge_db`（需先执行 `python build_knowledge.py`） |

## 2. 安装接口依赖

```bash
# 在项目根目录执行
pip install -r jmeter/requirements-api.txt
```

## 3. 启动压测服务

```bash
python src/api_server.py
```

默认监听 `http://0.0.0.0:5000`，会优先使用 waitress（支持并发）。

可用接口：

- `GET  /health` — 健康检查
- `POST /rag/query` — 仅检索 + 生成 Prompt（推荐压测，无 LLM 费用）
- `POST /rag/ask` — 检索 + LLM 回答
  - 设 `RAG_API_MOCK_LLM=true`：Mock LLM，返回固定字符串（推荐，只测自身链路）
  - 设 `RAG_API_ENABLE_LLM=true`：调用真实 LLM（有费用，不适合高压）
- `POST /rag/ask_mock` — 检索 + Mock LLM（与 `/rag/ask` 的 Mock 模式等价）

## 4. Mock LLM 方案

压测时 LLM 通常是瓶颈，也担心费用和限流。建议把 LLM 调用 Mock 掉，只测 RAG 自身链路。

### 方案 A：接口层直接 Mock（最简单）

启动 `api_server.py` 时带上环境变量：

```bash
# Windows CMD
set RAG_API_MOCK_LLM=true
python src/api_server.py

# Windows PowerShell
$env:RAG_API_MOCK_LLM="true"
python src/api_server.py

# Linux/macOS
RAG_API_MOCK_LLM=true python src/api_server.py
```

此时访问 `/rag/ask` 会返回固定回答，不调用任何外部 LLM。

可选：模拟 LLM 延迟（毫秒）：

```bash
MOCK_LLM_DELAY_MS=200 RAG_API_MOCK_LLM=true python src/api_server.py
```

### 方案 B：独立 Mock LLM 服务（可测试 CLI）

如果还想测试 `src/rag_with_llm.py` 命令行本身，可启动独立 Mock LLM：

```bash
# 终端 1：启动 Mock LLM
python src/mock_llm_server.py

# 终端 2：让 rag_with_llm.py 指向 Mock LLM
set LLM_PROVIDER=deepseek
set DEEPSEEK_API_KEY=fake-key
set LLM_API_URL=http://127.0.0.1:5001/v1/chat/completions
python src/rag_with_llm.py
```

Mock 服务默认端口 `5001`，支持 OpenAI/DeepSeek/SiliconFlow/智谱 v4 和通义千问两种响应格式。

## 5. 手动验证接口

```bash
curl -X POST http://127.0.0.1:5000/rag/query \
     -H "Content-Type: application/json" \
     -d '{"question":"什么是幂等性测试"}'
```

返回 JSON 包含 `documents`、`distances`、`prompt`。

## 6. 运行 JMeter 压测

### GUI 模式（调试）

```bash
# Windows
%JMETER_HOME%\bin\jmeter.bat -t jmeter\rag_load_test.jmx

# Linux/macOS
$JMETER_HOME/bin/jmeter -t jmeter/rag_load_test.jmx
```

### CLI 模式（正式压测，推荐）

```bash
# 10 线程、循环 10 次，持续 60 秒可按需调整
# 检索链路
jmeter -n -t jmeter/rag_load_test.jmx -l jmeter/result.jtl -e -o jmeter/report

# 完整链路（LLM Mock）
jmeter -n -t jmeter/rag_load_test_ask_mock.jmx -l jmeter/result_mock.jtl -e -o jmeter/report_mock
```

结果会生成 HTML 报告：`jmeter/report/index.html`。

## 7. 调整压测参数

打开 `rag_load_test.jmx`，重点关注：

- **线程数**（Number of Threads）：模拟并发用户数
- **Ramp-Up 时间**：启动所有线程所需秒数
- **循环次数**（Loop Count）或 **持续时间**（Scheduler）
- **请求地址**：默认 `127.0.0.1:5000`，部署到服务器后请修改
- **CSV 数据**：`questions.csv`，可按需替换为业务问题

## 8. 压测建议

1. **先压 `/rag/query`**：只测检索 + Prompt 生成，使用 `rag_load_test.jmx`。
2. **再用 `/rag/ask_mock` 压完整链路**：LLM 已 Mock，使用 `rag_load_test_ask_mock.jmx`。
3. **最后压 `/rag/ask`**：真实 LLM 并发低、成本高，建议小流量短时长，且需设置 `RAG_API_ENABLE_LLM=true`。
4. **监控指标**：
   - 平均/最大响应时间
   - TPS（每秒事务数）
   - 错误率
   - 服务器 CPU / 内存 / 磁盘 IO
5. **避免在 ChromaDB 同一目录并发写入**：压测阶段只读查询不会破坏知识库。

## 9. 常见问题

### 模型加载慢
首次启动会下载/加载 `BAAI/bge-large-zh-v1.5`（约 1GB），请提前加载一次，确保压测时模型已在内存。

### 响应时间过高
- 检查是否启用了 LLM（真实 LLM 通常是瓶颈）。
- 检查 embedding 模型是否运行在 CPU，可考虑 GPU。
- 适当增加线程数前，先确认单机资源是否充足。

### JMeter 报连接超时
- 确认 `src/api_server.py` 已启动且端口正确。
- 检查防火墙/安全组是否放行 5000 端口。
