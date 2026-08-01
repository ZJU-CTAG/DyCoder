import os
from typing import List

from src.context_collector.Retriever import BaseRetriever
from src.util.preprocess_data import extract_structure

from llama_index.core import Document
from llama_index.retrievers.bm25 import BM25Retriever


class BM25FunctionRetriever(BaseRetriever):
    def __init__(
            self,
            namespace,
            target_path,
            structure,
            requirement,
            target_function_name,
            model_name,
            backend,
            logger,
            **kwargs,
    ):
        super().__init__(namespace, target_path, structure, requirement)

        self.model_name = model_name
        self.backend = backend
        self.logger = logger

        self.documents: List[Document] = []
        self.retriever = None

    def build(self):
        """
        使用 llama-index 构建 BM25（仅内存，不落盘）
        """

        files, classes, functions = extract_structure(self.structure)

        if not functions:
            self.logger.warning("No functions found in repository structure.")
            return -1

        self.logger.info(f"Start building BM25 retriever for {len(functions)} functions")

        documents = []

        for func in functions:
            code_text = func.get("text", "")

            if not isinstance(code_text, str):
                if isinstance(code_text, list):
                    code_text = "\n".join(map(str, code_text))
                else:
                    code_text = str(code_text)

            if not code_text.strip():
                continue

            doc = Document(
                text=code_text,
                metadata={
                    "file_name": func.get("file", ""),
                    "function_name": func.get("name", "")
                }
            )

            documents.append(doc)

        if not documents:
            self.logger.warning("No valid documents to build BM25.")
            return -1

        self.documents = documents

        # 动态设置 similarity_top_k，不超过文档数量
        actual_top_k = min(5, len(documents))

        self.retriever = BM25Retriever.from_defaults(
            nodes=self.documents,
            similarity_top_k=actual_top_k  # 确保不超过文档数量
        )

        self.logger.info(f"BM25 retriever built successfully with {len(documents)} documents, top_k={actual_top_k}")


    def retrieve(self, query_code: str, top_k: int = 5):
        if self.retriever is None:
            self.logger.info("BM25 retriever not built, start building now.")
            self.build()

        if self.retriever is None:
            raise ValueError("BM25 retriever build failed. No data available.")

        # 动态设置 top_k，但不超过实际文档数量
        actual_top_k = min(top_k, len(self.documents))
        self.retriever.similarity_top_k = actual_top_k

        # 如果实际文档数量为0，直接返回空结果
        if actual_top_k == 0:
            self.logger.warning("No documents available for retrieval.")
            return []

        results = self.retriever.retrieve(query_code)

        formatted_results = []

        for item in results:
            node = item.node

            formatted_results.append({
                "file_name": node.metadata.get("file_name", ""),
                "function_name": node.metadata.get("function_name", ""),
                "score": float(item.score),
                "code": node.get_text()
            })

        return formatted_results
