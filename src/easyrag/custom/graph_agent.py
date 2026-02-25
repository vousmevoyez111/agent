import operator
from typing import Annotated, List, TypedDict, Union

from langgraph.graph import StateGraph, END
from .template import QA_TEMPLATE
from ..pipeline.pipeline import EasyRAGPipeline
from llama_index.core.schema import NodeWithScore

class AgentState(TypedDict):
    """
    The state of our graph.
    """
    query: str
    documents: List[NodeWithScore]
    answer: str
    steps: Annotated[list, operator.add]

class EasyLangGraphAgent:
    def __init__(self, config):
        self.config = config
        self.rag_pipeline = EasyRAGPipeline(config)
        self.workflow = self._build_graph()
        self.app = self.workflow.compile()

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        # Define the nodes
        workflow.add_node("retrieve", self.retrieve)
        workflow.add_node("generate", self.generate)

        # Build the edges
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)

        return workflow

    async def retrieve(self, state: AgentState):
        """
        Retrieve documents based on the query.
        """
        print("---RETRIEVING---")
        query = state["query"]
        
        # Use existing EasyRAG retrieval logic
        # We reuse the dense/sparse/hybrid logic from the pipeline
        query_bundle = self.rag_pipeline.build_query_bundle(query)
        
        # Simplified retrieval for graph: use the combined retriever
        # Note: In real setup, we might want to split dense/sparse into nodes
        nodes = await self.rag_pipeline.retriever.aretrieve(query_bundle)
        
        if self.rag_pipeline.reranker:
            nodes = self.rag_pipeline.reranker.postprocess_nodes(nodes, query_bundle)

        return {"documents": nodes, "steps": ["retrieve"]}

    async def generate(self, state: AgentState):
        """
        Generate answer based on retrieved documents.
        """
        print("---GENERATING---")
        query = state["query"]
        documents = state["documents"]
        
        contents = [self.rag_pipeline.get_node_content(node) for node in documents]
        context_str = "\n\n".join(
            [f"### 文档{i}: {content}" for i, content in enumerate(contents)]
        )
        
        fmt_qa_prompt = self.rag_pipeline.qa_template.format(
            context_str=context_str, query_str=query
        )
        
        ret = await self.rag_pipeline.generation(self.rag_pipeline.llm, fmt_qa_prompt)
        
        return {"answer": ret.text, "steps": ["generate"]}

    async def run(self, query: str):
        """
        Execute the graph.
        """
        inputs = {"query": query, "steps": []}
        config = {"configurable": {"thread_id": "1"}}
        result = await self.app.ainvoke(inputs, config)
        return result
