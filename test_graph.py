import asyncio
import os
import sys

# Add src to path
sys.path.append(os.path.abspath("src"))

from easyrag.utils import get_yaml_data
from easyrag.custom.graph_agent import EasyLangGraphAgent

async def test_agent():
    config_path = "src/configs/easyrag.yaml"
    config = get_yaml_data(config_path)
    
    # We might need to mock some parts if we don't want to run full retrieval
    # But let's try to initialize it since we have the data
    print("Initializing Agent...")
    agent = EasyLangGraphAgent(config)
    
    query = "交换机出现丢包如何处理？"
    print(f"Running query: {query}")
    
    result = await agent.run(query)
    
    print("\n--- RESULTS ---")
    print(f"Answer: {result['answer']}")
    print(f"Steps taken: {result['steps']}")
    print(f"Documents retrieved: {len(result['documents'])}")

if __name__ == "__main__":
    asyncio.run(test_agent())
