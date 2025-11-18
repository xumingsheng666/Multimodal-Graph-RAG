import os
import sys
import asyncio
import random
from pathlib import Path
sys.path.insert(0, '/root/autodl-tmp/PathRAG_deployment/PathRAG')

from PathRAG.multimodal_pathrag import AdvancedMultiModalPathRAG
from PathRAG.base import MultiModalQueryParam
from PathRAG.custom_llm import gemini_flash_complete, qwen_embedding
import logging

logging.basicConfig(level=logging.INFO)

async def test_dunhuang_murals():
    print("="*70)
    print("敦煌壁画多模态知识图谱构建测试")
    print("="*70)
    
    # 1. 检查敦煌图像目录
    dunhuang_dir = "/root/autodl-tmp/images"
    if not os.path.exists(dunhuang_dir):
        print(f"错误：找不到敦煌图像目录 {dunhuang_dir}")
        return
    
    # 获取所有图像文件
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        image_files.extend(Path(dunhuang_dir).glob(ext))
    
    print(f"\n📸 发现 {len(image_files)} 张敦煌壁画图像")
    
    # 2. 随机选择一部分图像进行测试（避免处理太多）
    sample_size = min(5, len(image_files))  # 最多处理20张
    selected_images = random.sample(image_files, sample_size)
    selected_images = [str(img) for img in selected_images]
    
    print(f"📌 随机选择 {sample_size} 张图像进行测试")
    for i, img in enumerate(selected_images[:5], 1):  # 显示前5个
        print(f"  {i}. {os.path.basename(img)}")
    if sample_size > 5:
        print(f"  ... 以及其他 {sample_size-5} 张图像")
    
    # 3. 准备相关的文本知识
    dunhuang_texts = [
        """
        敦煌莫高窟壁画知识：
        敦煌壁画是敦煌艺术的主要组成部分，规模巨大，内容丰富。
        壁画主要描绘佛教故事、经变画、佛教史迹、神话故事和供养人画像等。
        艺术风格融合了中原、西域和印度的文化特色。
        色彩运用丰富，包括石青、石绿、朱砂、赭石等矿物颜料。
        """,
        """
        敦煌壁画的主要题材：
        1. 佛传故事：描绘释迦牟尼的生平事迹
        2. 本生故事：佛陀前世的故事
        3. 经变画：将佛经内容图像化，如西方净土变、药师净土变
        4. 飞天形象：敦煌艺术的标志性形象，象征着佛国世界的美好
        5. 供养人像：出资开窟造像的功德主画像
        """,
        """
        敦煌壁画的艺术特征：
        线描技法精湛，有"曹衣出水"、"吴带当风"等不同风格。
        色彩层次丰富，善用对比色和渐变色。
        构图严谨，场面宏大，人物众多而不杂乱。
        装饰性强，图案化的处理手法独特。
        不同时期风格演变：北朝的粗犷、隋唐的华丽、宋元的世俗化。
        """
    ]
    
    # 4. 初始化多模态RAG系统
    print("\n🔧 初始化多模态PathRAG系统...")
    
    WORKING_DIR = "/root/autodl-tmp/PathRAG_deployment/dunhuang_workspace"
    if os.path.exists(WORKING_DIR):
        import shutil
        shutil.rmtree(WORKING_DIR)
    os.makedirs(WORKING_DIR)
    
    mm_rag = AdvancedMultiModalPathRAG(
        working_dir=WORKING_DIR,
        llm_model_func=gemini_flash_complete,
        embedding_func=qwen_embedding,
        use_clip=True,
        chunk_token_size=800,
        log_level="INFO"
    )
    
    print("✓ 系统初始化完成\n")
    
    # 5. 插入文本和图像数据
    print("📥 构建敦煌壁画知识图谱...")
    
    # 分批处理图像，避免一次处理太多
    batch_size = 5
    for i in range(0, len(selected_images), batch_size):
        batch_images = selected_images[i:i+batch_size]
        print(f"\n处理第 {i//batch_size + 1} 批图像 ({len(batch_images)} 张)...")
        
        try:
            await mm_rag.insert_multimodal_enhanced(
                texts=dunhuang_texts if i == 0 else None,  # 只在第一批插入文本
                images=batch_images,
                extract_visual_details=True
            )
            print(f"✓ 第 {i//batch_size + 1} 批处理完成")
        except Exception as e:
            print(f"⚠️ 第 {i//batch_size + 1} 批处理出错: {e}")
            continue
    
    print("\n✅ 知识图谱构建完成！")
    
    # 6. 测试查询
    print("\n" + "="*70)
    print("🔍 测试敦煌壁画查询")
    print("="*70)
    
    test_queries = [
        {
            "text": "敦煌壁画中的飞天形象有什么特点？",
            "description": "文本查询 - 飞天特征"
        },
        {
            "text": "壁画的色彩运用有哪些特色？",
            "description": "文本查询 - 色彩艺术"
        },
        {
            "text": "这幅壁画展现了什么内容？",
            "image": selected_images[0] if selected_images else None,
            "description": "图文结合查询"
        },
        {
            "text": "敦煌艺术的文化融合体现在哪些方面？",
            "description": "文化融合查询"
        },
        {
            "image": selected_images[1] if len(selected_images) > 1 else None,
            "description": "纯图像查询"
        }
    ]
    
    for i, query_data in enumerate(test_queries, 1):
        print(f"\n{'='*50}")
        print(f"查询 {i}: {query_data['description']}")
        
        text_query = query_data.get('text')
        image_query = query_data.get('image')
        
        if text_query:
            print(f"📝 文本: {text_query}")
        if image_query:
            print(f"🖼️ 图像: {os.path.basename(image_query)}")
        
        try:
            response = await mm_rag.query_multimodal_advanced(
                text_query=text_query,
                image_query=image_query,
                use_clip_retrieval=True,
                param=MultiModalQueryParam(
                    mode="hybrid",
                    modality_weight={
                        "text": 0.4,
                        "visual": 0.4,
                        "cross_modal": 0.2
                    }
                )
            )
            
            print(f"\n💬 回答:")
            print(response[:500])  # 显示前500字符
            if len(response) > 500:
                print("...")
                
        except Exception as e:
            print(f"❌ 查询失败: {e}")
    
    # 7. 系统统计
    print("\n" + "="*70)
    print("📊 系统统计")
    print("="*70)
    
    # 尝试获取知识图谱统计信息
    try:
        graph = mm_rag.chunk_entity_relation_graph._graph
        print(f"✓ 知识图谱规模:")
        print(f"  - 节点总数: {graph.number_of_nodes()}")
        print(f"  - 边总数: {graph.number_of_edges()}")
        
        # 统计不同类型的节点
        node_types = {}
        for node, data in graph.nodes(data=True):
            # 检查节点名称前缀
            if node.startswith('VISUAL_'):
                modality = 'visual'
            elif 'modality' in data:
                modality = data['modality']
            else:
                modality = 'text'
            node_types[modality] = node_types.get(modality, 0) + 1
        
        print(f"\n✓ 节点类型分布:")
        for modality, count in node_types.items():
            print(f"  - {modality}: {count} 个")
            
    except Exception as e:
        print(f"⚠️ 无法获取统计信息: {e}")
    
    print("\n" + "="*70)
    print("🎉 敦煌壁画多模态RAG测试完成！")
    print("="*70)

if __name__ == "__main__":
    asyncio.run(test_dunhuang_murals())