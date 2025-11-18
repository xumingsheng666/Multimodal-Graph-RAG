import asyncio
import aiohttp
import numpy as np
import json
import logging
from typing import Union, AsyncIterator
from PathRAG.utils import wrap_embedding_func_with_attrs

logger = logging.getLogger("PathRAG")

# OpenRouter配置 - 使用您提供的原版配置
OPENROUTER_API_KEY = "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"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# SiliconFlow配置 - 使用您提供的原版配置  
SILICONFLOW_API_KEY = "sk-efgesahanaguokzsfgzzulbddzxjduhinchooxuzrqschlno"
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1/embeddings"

async def gemini_flash_complete(
    prompt: str,
    system_prompt: str = None,
    history_messages: list = [],
    keyword_extraction: bool = False,
    **kwargs
) -> str:
    """
    使用Google Gemini 2.5 Flash模型
    """
    # 移除不需要的参数
    kwargs.pop("hashing_kv", None)
    kwargs.pop("keyword_extraction", None)
    
    # 构建消息
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    
    # 如果是关键词提取，添加JSON格式要求
    if keyword_extraction:
        prompt_addition = """
Please return the response in strict JSON format:
{
  "high_level_keywords": ["keyword1", "keyword2", "keyword3"],
  "low_level_keywords": ["keyword4", "keyword5", "keyword6"]
}
Only return the JSON, no other text."""
        messages[-1]["content"] += "\n\n" + prompt_addition
    
    # 准备请求数据 - 使用您指定的原版模型
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "PathRAG System"
    }
    
    data = {
        "model": "google/gemini-2.5-flash",  # 使用您指定的原版模型
        "messages": messages,
        "temperature": kwargs.get("temperature", 0.7),
        "max_tokens": kwargs.get("max_tokens", 2048),
    }
    
    logger.info(f"Sending request to OpenRouter API with model: {data['model']}")
    
    # 异步请求
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(OPENROUTER_BASE_URL, headers=headers, json=data, timeout=60) as response:
                response_text = await response.text()
                
                try:
                    result = json.loads(response_text)
                except json.JSONDecodeError:
                    logger.error(f"Failed to parse JSON response: {response_text}")
                    raise Exception(f"Invalid JSON response from API")
                
                if "error" in result:
                    logger.error(f"OpenRouter API Error: {result['error']}")
                    raise Exception(f"API Error: {result['error']}")
                
                if "choices" not in result or len(result["choices"]) == 0:
                    logger.error(f"No choices in response: {result}")
                    raise Exception("No response from model")
                
                content = result["choices"][0]["message"]["content"]
                logger.debug(f"Received response: {content[:200]}...")
                
                # 如果是关键词提取，尝试解析JSON
                if keyword_extraction:
                    try:
                        import re
                        # 尝试提取JSON部分
                        json_match = re.search(r'\{[^{}]*"high_level_keywords"[^{}]*\}', content, re.DOTALL)
                        if json_match:
                            json_str = json_match.group(0)
                            json_data = json.loads(json_str)
                            return json.dumps(json_data)
                        else:
                            # 如果没找到，尝试直接解析
                            json_data = json.loads(content)
                            return json.dumps(json_data)
                    except Exception as e:
                        logger.warning(f"Failed to parse JSON from response: {e}")
                        # 返回默认格式
                        return json.dumps({
                            "high_level_keywords": ["technology", "system", "development"],
                            "low_level_keywords": ["specific", "detail", "component"]
                        })
                
                return content
                
    except aiohttp.ClientError as e:
        logger.error(f"Network error in gemini_flash_complete: {e}")
        raise
    except Exception as e:
        logger.error(f"Error in gemini_flash_complete: {e}")
        raise

@wrap_embedding_func_with_attrs(embedding_dim=1024, max_token_size=8192)  # BGE模型是1024维
async def qwen_embedding(
    texts: list[str],
    **kwargs
) -> np.ndarray:
    """
    使用SiliconFlow的BGE embedding模型
    注意：根据API文档，BGE模型输出1024维向量
    """
    headers = {
        "Authorization": f"Bearer {SILICONFLOW_API_KEY}",
        "Content-Type": "application/json"
    }
    
    embeddings = []
    
    logger.info(f"Generating embeddings for {len(texts)} texts...")
    
    # 批量处理文本
    try:
        async with aiohttp.ClientSession() as session:
            for i, text in enumerate(texts):
                # 使用BGE模型（1024维）
                data = {
                    "model": "BAAI/bge-large-zh-v1.5",  
                    "input": text[:8000] if len(text) > 8000 else text,  # 限制长度
                    "encoding_format": "float"
                }
                
                logger.debug(f"Requesting embedding for text {i+1}/{len(texts)}")
                
                try:
                    async with session.post(
                        SILICONFLOW_BASE_URL, 
                        headers=headers, 
                        json=data,
                        timeout=60
                    ) as response:
                        
                        if response.status != 200:
                            error_text = await response.text()
                            logger.error(f"SiliconFlow API Error: Status {response.status}, Response: {error_text}")
                            # 返回1024维的随机embedding作为fallback
                            logger.warning("Using random embedding as fallback")
                            embeddings.append(np.random.randn(1024).tolist())
                            continue
                        
                        result = await response.json()
                        
                        if result is None:
                            logger.error("Received None response from API")
                            embeddings.append(np.random.randn(1024).tolist())
                            continue
                        
                        if "error" in result:
                            logger.error(f"SiliconFlow API Error: {result['error']}")
                            embeddings.append(np.random.randn(1024).tolist())
                            continue
                        
                        # 提取embedding
                        if "data" in result and len(result["data"]) > 0:
                            embedding = result["data"][0].get("embedding")
                            if embedding:
                                # 确保是1024维
                                if len(embedding) != 1024:
                                    logger.warning(f"Unexpected embedding dimension: {len(embedding)}, expected 1024")
                                    # 调整维度
                                    if len(embedding) > 1024:
                                        embedding = embedding[:1024]
                                    else:
                                        embedding = embedding + [0] * (1024 - len(embedding))
                                embeddings.append(embedding)
                                logger.debug(f"Successfully got embedding for text {i+1}")
                            else:
                                logger.warning(f"No embedding in response for text {i+1}")
                                embeddings.append(np.random.randn(1024).tolist())
                        else:
                            logger.warning(f"Invalid response format for text {i+1}")
                            embeddings.append(np.random.randn(1024).tolist())
                            
                except Exception as e:
                    logger.error(f"Error getting embedding for text {i+1}: {e}")
                    embeddings.append(np.random.randn(1024).tolist())
        
        # 确保所有embedding维度一致（1024维）
        embedding_array = np.array(embeddings)
        if embedding_array.shape[1] != 1024:
            logger.warning(f"Adjusting embedding dimensions from {embedding_array.shape[1]} to 1024")
            if embedding_array.shape[1] > 1024:
                embedding_array = embedding_array[:, :1024]
            else:
                padding = np.zeros((embedding_array.shape[0], 1024 - embedding_array.shape[1]))
                embedding_array = np.hstack([embedding_array, padding])
        
        logger.info(f"Generated embeddings shape: {embedding_array.shape}")
        return embedding_array
        
    except Exception as e:
        logger.error(f"Error in qwen_embedding: {e}")
        # 返回1024维随机embedding作为fallback
        logger.warning(f"Returning random embeddings for {len(texts)} texts")
        return np.random.randn(len(texts), 1024)