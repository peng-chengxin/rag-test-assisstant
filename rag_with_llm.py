import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

LLM_PROVIDER = "siliconflow" 

SILICONFLOW_API_KEY = "REDACTED"  
SILICONFLOW_MODEL = "Qwen/Qwen2.5-7B-Instruct"

ZHIPU_API_KEY = ""
ZHIPU_MODEL = "glm-4-flash"  

OPENAI_API_KEY = ""
OPENAI_MODEL = "gpt-3.5-turbo"

DEEPSEEK_API_KEY = ""
DEEPSEEK_MODEL = "deepseek-chat"

TONGYI_API_KEY = ""
TONGYI_MODEL = "qwen-turbo"

CHROMA_PATH = r"C:\Users\24619\Desktop\rag_test_assistant\test_knowledge_db"


EMBEDDING_MODEL = "all-MiniLM-L6-v2"

TOP_K = 3  


import os
import chromadb
from sentence_transformers import SentenceTransformer
import requests
import json


def get_llm_config():
    """根据选择的提供商返回配置"""
    if LLM_PROVIDER == "siliconflow":
        return {
            "api_key": SILICONFLOW_API_KEY,
            "model": SILICONFLOW_MODEL,
            "url": "https://api.siliconflow.cn/v1/chat/completions",
            "headers": {"Authorization": f"Bearer {SILICONFLOW_API_KEY}"}
        }
    if LLM_PROVIDER == "zhipu":
        return {
            "api_key": ZHIPU_API_KEY,
            "model": ZHIPU_MODEL,
            "url": "https://open.bigmodel.cn/api/paas/v4/chat/completions",
            "headers": {"Authorization": f"Bearer {ZHIPU_API_KEY}"}
        }
    elif LLM_PROVIDER == "openai":
        return {
            "api_key": OPENAI_API_KEY,
            "model": OPENAI_MODEL,
            "url": "https://api.openai.com/v1/chat/completions",
            "headers": {"Authorization": f"Bearer {OPENAI_API_KEY}"}
        }
    elif LLM_PROVIDER == "deepseek":
        return {
            "api_key": DEEPSEEK_API_KEY,
            "model": DEEPSEEK_MODEL,
            "url": "https://api.deepseek.com/v1/chat/completions",
            "headers": {"Authorization": f"Bearer {DEEPSEEK_API_KEY}"}
        }
    elif LLM_PROVIDER == "tongyi":
        return {
            "api_key": TONGYI_API_KEY,
            "model": TONGYI_MODEL,
            "url": "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation",
            "headers": {"Authorization": f"Bearer {TONGYI_API_KEY}"}
        }
    else:
        raise ValueError(f"不支持的 LLM 提供商: {LLM_PROVIDER}")


def ask_llm(question, context):
    """调用 LLM 生成回答"""
    config = get_llm_config()
    
    # 构建提示词
    prompt = f"""你是一个软件测试专家。请根据以下参考资料，回答用户的问题。

参考资料：
{context}

用户问题：{question}

请用中文回答，简洁明了。"""

    if LLM_PROVIDER == "tongyi":
        payload = {
            "model": config["model"],
            "input": {
                "messages": [
                    {"role": "system", "content": "你是一个软件测试专家"},
                    {"role": "user", "content": prompt}
                ]
            }
        }
    else:
        payload = {
            "model": config["model"],
            "messages": [
                {"role": "system", "content": "你是一个软件测试专家"},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.7
        }

    try:
        response = requests.post(
            config["url"],
            headers={**config["headers"], "Content-Type": "application/json"},
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        result = response.json()
        
        if LLM_PROVIDER == "tongyi":
            return result["output"]["text"]
        else:
            return result["choices"][0]["message"]["content"]
            
    except Exception as e:
        return f"【LLM 调用失败】{str(e)}\n\n请检查：1. API Key 是否正确 2. 网络是否通畅 3. 账户余额是否充足"


def query_knowledge(question):
    """检索知识库"""

    print("正在加载嵌入模型...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    
    print("正在连接知识库...")
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection("test_knowledge")
    
    query_embedding = embedder.encode(question).tolist()
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K
    )
    
    return results


def main():
    print("=" * 50)
    print("🤖 RAG 测试助手（带 LLM）")
    print("=" * 50)
    print(f"当前 LLM: {LLM_PROVIDER} | 模型: {get_llm_config()['model']}")
    print("输入 'quit' 退出")
    print("-" * 50)
    
    while True:
        question = input("\n📝 你的问题: ").strip()
        
        if question.lower() in ["quit", "exit", "q"]:
            print("再见！")
            break
        
        if not question:
            continue
        
        print("\n🔍 正在检索知识库...")
        results = query_knowledge(question)
        
        contexts = []
        for i, (doc, distance) in enumerate(zip(results["documents"][0], results["distances"][0]), 1):
            contexts.append(f"[{i}] {doc}")
            print(f"  找到相关片段 {i} (相似度: {1-distance:.3f})")
        
        context = "\n\n".join(contexts)
        
        print("\n🤖 正在生成回答...")
        answer = ask_llm(question, context)
        
        print("\n" + "=" * 50)
        print("📌 回答：")
        print(answer)
        print("=" * 50)


if __name__ == "__main__":
    main()