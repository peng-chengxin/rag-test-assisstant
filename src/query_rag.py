import os
from dotenv import load_dotenv

load_dotenv()

os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

import chromadb
import json
from chromadb.utils import embedding_functions

def story_to_json(story: str, context: str = None, extra: dict = None) -> str:
    """
    接收用户输入的 story，可选传入检索到的 context，导出标准 JSON 字符串
    
    参数:
        story: 用户原始输入文本
        context: 检索到的参考信息（可选）
        extra: 可选的附加字段（如来源、时间、类型等）
    
    返回:
        JSON 格式的字符串（UTF-8，中文不转义）
    """
    data = {
        "input": {
            "story": story.strip(),
            "type": "user_query"
        }
    }
    
    # 如果有检索结果，加入参考信息
    if context:
        data["retrieval"] = {
            "context": context,
            "source": "chroma_db",
            "method": "vector_similarity"
        }
    
    if extra:
        data["meta"] = extra
    
    return json.dumps(data, ensure_ascii=False, indent=2)


def build_prompt(context: str, question: str) -> str:
    """
    构建RAG问答的Prompt
    - 对context中的特殊字符进行转义处理
    - 使用明确的分隔标记，方便LLM解析
    """
    # 清理context：去除首尾空白，标准化换行
    context = context.strip().replace("\r\n", "\n")
    
    # 如果context包含三引号，替换为单引号避免冲突
    context = context.replace('"""', '"')
    
    return f"""<<||<|system|>
你是一个专业的金融合规知识助手。请严格基于参考信息回答问题，禁止编造。

<<||<|reference|>
{context}
<<||<|/reference|>

<<||<|instruction|>
1. 优先使用参考信息中的内容回答
2. 如果参考信息不足，明确说明"根据现有资料无法确定"
3. 回答简洁准确，控制在200字以内
4. 禁止输出与参考信息矛盾的内容
<<||<|/instruction|>

<<||<|user|>
{question}
<<||<|/user|>

<<||<|assistant|>
"""


# ========== 初始化 ChromaDB ==========
COLLECTION_NAME = "test_knowledge"
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5")

client = chromadb.PersistentClient(path="./test_knowledge_db")

embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL,
    device="cpu"  # MVP 阶段默认 CPU；GPU 环境可改为 cuda
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_func
)


def ask(question):
    """RAG 检索 + Prompt 构建 + JSON 输出"""
    
    # 1. 检索
    results = collection.query(query_texts=[question], n_results=2)
    
    if not results['documents'][0]:
        print("⚠️ 知识库为空，请先添加文档！")
        return
    
    # 2. 拼接上下文
    context = "\n---\n".join(results['documents'][0])
    
    # 3. 构建Prompt（改进版）
    prompt = build_prompt(context, question)
    
    # 4. 构建JSON输出（给下游系统/LLM解析）
    json_output = story_to_json(question, context=context)
    
    # 5. 打印检索结果
    print("\n=== 检索结果 ===")
    for i, doc in enumerate(results['documents'][0]):
        print(f"\n【结果 {i+1}】")
        print(doc)
        print(f"相似度距离: {results['distances'][0][i]:.4f}")
    
    # 6. 打印JSON输出
    print("\n" + "="*50)
    print("=== JSON 输出（给下游系统/LLM）===")
    print(json_output)
    
    # 7. 打印构建好的Prompt
    print("\n" + "="*50)
    print("=== 构建的Prompt（直接给LLM）===")
    print(prompt)
    print("="*50)


# ========== 主循环 ==========
if __name__ == "__main__":
    print("RAG 测试助手已启动，输入 'exit' 退出：")
    while True:
        q = input("\n你的问题: ")
        if q.lower() == 'exit':
            break
        ask(q)