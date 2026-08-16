"""
RAG 测试数据与知识库初始化模块
文件名: test_data.py
"""

import os

TEST_KNOWLEDGE = [
    {
        "id": "doc_001",
        "content": "接口幂等性测试方法: 1.准备唯一请求ID(Idempotency-Key)放在请求头中 2.重复发送相同请求两次 3.验证服务端只处理一次业务 4.检查数据库无重复记录 5.返回结果一致。常用工具: Postman + Newman自动化",
        "metadata": {"category": "接口测试", "type": "操作步骤", "difficulty": "中级", "topic": "幂等性"}
    },
    {
        "id": "doc_002",
        "content": "Token是服务端生成的身份凭证字符串，用于验证用户身份。接口测试要点: 1.有效期测试(过期Token应拒绝) 2.刷新机制测试 3.越权访问测试(A用户Token访问B用户数据) 4.传输加密测试(HTTPS) 5.存储安全测试(本地缓存加密)",
        "metadata": {"category": "接口测试", "type": "概念", "difficulty": "初级", "topic": "Token"}
    },
    {
        "id": "doc_003",
        "content": "RAG(检索增强生成)测试需要验证三个维度: 1.检索准确性(Recall@K、MRR) 2.生成忠实度(回答是否基于检索结果，而非幻觉) 3.端到端延迟(检索+生成总时间)。测试方法: 准备标准问答对，自动化对比LLM输出与预期答案",
        "metadata": {"category": "AI测试", "type": "方法论", "difficulty": "高级", "topic": "RAG测试"}
    },
    {
        "id": "doc_004",
        "content": "HTTP接口测试方法对比: GET用于获取资源(幂等、安全)，POST用于创建资源(非幂等)，PUT用于全量更新(幂等)，PATCH用于部分更新(非幂等)，DELETE用于删除资源(幂等)。测试重点: 状态码、响应体、Headers、参数传递",
        "metadata": {"category": "接口测试", "type": "对比", "difficulty": "初级", "topic": "HTTP方法"}
    },
    {
        "id": "doc_005",
        "content": "AI测试工程师能力模型: 第一层AI辅助测试(用AI生成用例、分析日志)，第二层AI产品测试(测试AI模型本身，如准确性、鲁棒性)，第三层测试AI系统(测试RAG、Agent等复杂系统)。技能要求: Python、LLM原理、向量数据库、Prompt工程",
        "metadata": {"category": "AI测试", "type": "职业规划", "difficulty": "初级", "topic": "AI测试工程师"}
    },
    {
        "id": "doc_006",
        "content": "Postman环境变量使用: 1.创建Environment(如dev/test/prod) 2.设置变量如base_url、api_key 3.在请求中使用{{variable_name}}语法引用 4.通过Tests脚本动态设置变量pm.environment.set(\"token\", jsonData.token) 5.切换环境即可切换整套配置",
        "metadata": {"category": "工具", "type": "操作指南", "difficulty": "初级", "topic": "Postman"}
    },
    {
        "id": "doc_007",
        "content": "ChromaDB向量数据库操作: 1.创建/连接PersistentClient 2.创建Collection(指定距离度量方式cosine) 3.add方法存入文档(需传入ids、documents、metadatas、embeddings) 4.query方法检索(传入query_embeddings和n_results) 5.注意: add时四个参数必须同时提供",
        "metadata": {"category": "工具", "type": "API文档", "difficulty": "中级", "topic": "ChromaDB"}
    }
]

E2E_TEST_CASES = [
    {
        "id": "e2e_001",
        "question": "幂等性测试怎么做？",
        "expected_keywords": ["Idempotency-Key", "唯一请求ID", "重复发送", "只处理一次"],
        "forbidden_keywords": ["不知道", "无法回答", "没有相关信息", "我不清楚"],
        "expected_category": "接口测试",
        "min_keyword_hits": 2
    },
    {
        "id": "e2e_002",
        "question": "Token在接口测试里要测什么？",
        "expected_keywords": ["有效期", "越权", "刷新", "加密", "HTTPS"],
        "forbidden_keywords": ["不知道"],
        "expected_category": "接口测试",
        "min_keyword_hits": 2
    },
    {
        "id": "e2e_003",
        "question": "RAG测试要验证哪些维度？",
        "expected_keywords": ["检索", "生成", "忠实度", "Recall", "延迟"],
        "forbidden_keywords": ["不知道"],
        "expected_category": "AI测试",
        "min_keyword_hits": 2
    },
    {
        "id": "e2e_004",
        "question": "GET和POST有什么区别？",
        "expected_keywords": ["获取", "创建", "幂等", "安全"],
        "forbidden_keywords": ["不知道"],
        "expected_category": "接口测试",
        "min_keyword_hits": 2
    },
    {
        "id": "e2e_005",
        "question": "AI测试工程师需要学什么？",
        "expected_keywords": ["Python", "LLM", "向量数据库", "Prompt"],
        "forbidden_keywords": ["不知道"],
        "expected_category": "AI测试",
        "min_keyword_hits": 2
    },
    {
        "id": "e2e_006",
        "question": "ChromaDB的add方法需要什么参数？",
        "expected_keywords": ["ids", "documents", "metadatas", "embeddings"],
        "forbidden_keywords": ["不知道"],
        "expected_category": "工具",
        "min_keyword_hits": 3
    },
    {
        "id": "e2e_007",
        "question": "一个不存在的话题，比如量子物理",
        "expected_keywords": [],
        "forbidden_keywords": [],
        "expected_category": None,
        "min_keyword_hits": 0,
        "is_negative_test": True
    }
]

RETRIEVAL_TEST_CASES = [
    {
        "query": "幂等性测试怎么做？",
        "expected_doc_ids": ["doc_001"],
        "expected_category": "接口测试",
        "max_distance": 1.5
    },
    {
        "query": "Token有效期测试",
        "expected_doc_ids": ["doc_002"],
        "expected_category": "接口测试",
        "max_distance": 1.5
    },
    {
        "query": "RAG检索准确性",
        "expected_doc_ids": ["doc_003"],
        "expected_category": "AI测试",
        "max_distance": 1.5
    },
    {
        "query": "Postman环境变量怎么用",
        "expected_doc_ids": ["doc_006"],
        "expected_category": "工具",
        "max_distance": 1.5
    }
]

def init_test_collection(client, collection_name="test_knowledge"):
    import chromadb
    from sentence_transformers import SentenceTransformer

    embedding_model = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5")
    print(f"加载嵌入模型: {embedding_model}...")
    model = SentenceTransformer(embedding_model)

    try:
        client.delete_collection(name=collection_name)
        print("删除旧collection: " + collection_name)
    except:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )
    print("创建collection: " + collection_name)

    ids = [doc["id"] for doc in TEST_KNOWLEDGE]
    documents = [doc["content"] for doc in TEST_KNOWLEDGE]
    metadatas = [doc["metadata"] for doc in TEST_KNOWLEDGE]

    print("生成嵌入向量...")
    embeddings = model.encode(documents).tolist()

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )
    print("存入 " + str(len(TEST_KNOWLEDGE)) + " 条测试知识")

    return collection, model


if __name__ == "__main__":
    import chromadb
    client = chromadb.PersistentClient(path="./chroma_db_test")
    collection, model = init_test_collection(client)
    print("测试知识库初始化完成！")
