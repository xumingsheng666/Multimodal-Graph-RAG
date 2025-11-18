import os
import sys
sys.path.insert(0, '/root/autodl-tmp/PathRAG_deployment/PathRAG')

from PathRAG import PathRAG, QueryParam
from PathRAG.custom_llm import gemini_flash_complete, qwen_embedding

# 设置工作目录
WORKING_DIR = "/root/autodl-tmp/PathRAG_deployment/pathrag_workspace"

# 创建工作目录
if not os.path.exists(WORKING_DIR):
    os.makedirs(WORKING_DIR)
    print(f"Created working directory: {WORKING_DIR}")

# 初始化PathRAG
print("Initializing PathRAG...")
rag = PathRAG(
    working_dir=WORKING_DIR,
    llm_model_func=gemini_flash_complete,  # 使用自定义的Gemini函数
    embedding_func=qwen_embedding,         # 使用自定义的Qwen embedding函数
    llm_model_name="google/gemini-2.5-flash",
    llm_model_max_token_size=32768,
    chunk_token_size=1200,
    chunk_overlap_token_size=100,
    entity_extract_max_gleaning=1,
    entity_summary_to_max_tokens=500,
    enable_llm_cache=True,
    log_level="INFO",
    embedding_cache_config={
        "enabled": True,
        "similarity_threshold": 0.95,
        "use_llm_check": False,
    },
    embedding_batch_num=16,  # 批处理大小
    embedding_func_max_async=8,  # 并发数
    llm_model_max_async=4,  # LLM并发数
)

print("PathRAG initialized successfully!")

def test_system():
    """测试系统"""
    print("\n=== Testing PathRAG System ===")
    
    # 插入测试文档
    test_text = """
    Artificial Intelligence (AI) is revolutionizing various industries. 
    Machine learning, a subset of AI, enables computers to learn from data without explicit programming. 
    Deep learning, using neural networks, has achieved breakthrough results in computer vision and natural language processing.
    Companies like Google, Microsoft, and OpenAI are leading the AI research.
    """
    
    print("Inserting test document...")
    rag.insert(test_text)
    print("Document inserted successfully!")
    
    # 测试查询
    test_query = "What is the relationship between AI and machine learning?"
    print(f"\nQuerying: {test_query}")
    
    response = rag.query(test_query, param=QueryParam(mode="hybrid"))
    print(f"\nResponse: {response}")

def load_documents(folder_path):
    """批量加载文档"""
    if not os.path.exists(folder_path):
        print(f"Folder {folder_path} does not exist")
        return
    
    txt_files = [f for f in os.listdir(folder_path) if f.endswith(".txt")]
    print(f"Found {len(txt_files)} text files")
    
    for file_name in txt_files:
        file_path = os.path.join(folder_path, file_name)
        print(f"Loading {file_name}...")
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                content = file.read()
                rag.insert(content)
                print(f"✓ {file_name} loaded successfully")
        except Exception as e:
            print(f"✗ Error loading {file_name}: {e}")

def interactive_query():
    """交互式查询"""
    print("\n=== Interactive Query Mode ===")
    print("Type 'exit' to quit, 'help' for commands")
    
    while True:
        query = input("\nEnter your query: ").strip()
        
        if query.lower() == 'exit':
            break
        elif query.lower() == 'help':
            print("""
Commands:
  exit - Exit the program
  help - Show this help message
  load <path> - Load documents from a folder
  test - Run system test
            """)
        elif query.startswith('load '):
            folder_path = query[5:].strip()
            load_documents(folder_path)
        elif query == 'test':
            test_system()
        elif query:
            try:
                print("Processing query...")
                response = rag.query(query, param=QueryParam(mode="hybrid"))
                print(f"\nResponse:\n{response}")
            except Exception as e:
                print(f"Error: {e}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='PathRAG Deployment Script')
    parser.add_argument('--test', action='store_true', help='Run system test')
    parser.add_argument('--load', type=str, help='Load documents from folder')
    parser.add_argument('--query', type=str, help='Single query')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    
    args = parser.parse_args()
    
    if args.test:
        test_system()
    elif args.load:
        load_documents(args.load)
    elif args.query:
        response = rag.query(args.query, param=QueryParam(mode="hybrid"))
        print(f"Response: {response}")
    elif args.interactive:
        interactive_query()
    else:
        # 默认进入交互模式
        interactive_query()