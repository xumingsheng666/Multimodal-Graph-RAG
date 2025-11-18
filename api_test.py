import asyncio
import sys
sys.path.insert(0, '/root/autodl-tmp/PathRAG_deployment/PathRAG')
from PathRAG.custom_llm import gemini_flash_complete, qwen_embedding

async def test_apis():
    print("=== Testing APIs with Original Models ===\n")
    
    # 测试LLM
    print("Testing Google Gemini 2.5 Flash...")
    try:
        response = await gemini_flash_complete("What is artificial intelligence? Give a brief answer.")
        print(f"✓ LLM Response: {response[:200]}...\n")
    except Exception as e:
        print(f"✗ LLM Error: {e}\n")
    
    # 测试Embedding
    print("Testing BGE Embedding...")
    try:
        test_texts = ["artificial intelligence", "machine learning", "深度学习"]
        embeddings = await qwen_embedding(test_texts)
        print(f"✓ Embedding shape: {embeddings.shape}")
        print(f"  Dimension per vector: {embeddings.shape[1]}")
        print(f"  Number of vectors: {embeddings.shape[0]}")
    except Exception as e:
        print(f"✗ Embedding Error: {e}")

asyncio.run(test_apis())
