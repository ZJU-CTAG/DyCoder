import os
from src.context_collector.Retriever import BaseRetriever

from src.util.preprocess_data import extract_structure
from llama_index.core import Document, VectorStoreIndex
from llama_index.core import StorageContext, load_index_from_storage

INDEX_PREFIX = os.getenv("INDEX_PREFIX")

class VectorRetriever(BaseRetriever):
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
        self.max_tokens = 8192
        self.model_name = model_name
        self.backend = backend
        self.logger = logger
        self.MAX_CONTEXT_LENGTH = 32768 if "qwen2.5-7b" in model_name else 100000


    def index(self, embed_model, index_prefix: str=None):
        if index_prefix is None:
            index_dir = os.path.join(INDEX_PREFIX, self.namespace)
        else:
            index_dir = os.path.join(index_prefix, self.namespace)
        docstore_path = os.path.join(index_dir, "docstore.json")

        # 如果索引已存在，直接跳过
        if os.path.exists(docstore_path):
            self.logger.info(f"Index already exists at: {index_dir}, skip building.")
            return

        files, classes, functions = extract_structure(self.structure)

        if not functions:
            self.logger.warning("No functions found in repository structure.")
            return -1

        os.makedirs(index_dir, exist_ok=True)

        self.logger.info(f"Start building embedding index for {len(functions)} functions")
        self.logger.info(f"Index path: {index_dir}")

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
                    "file_name": func.get("file", "")
                }
            )

            documents.append(doc)

        storage_context = StorageContext.from_defaults()

        index = VectorStoreIndex.from_documents(
            documents=documents,
            embed_model=embed_model,
            storage_context=storage_context,
        )

        index.storage_context.persist(persist_dir=index_dir)

        self.logger.info("Embedding index build successfully")

    def retrieve(self, query_code: str, embed_model, top_k: int = 5, index_prefix: str=None):
        if index_prefix is None:
            index_dir = os.path.join(INDEX_PREFIX, self.namespace)
        else:
            index_dir = os.path.join(index_prefix, self.namespace)

        if not os.path.exists(index_dir):
            raise ValueError(f"Index not found at {index_dir}")

        storage_context = StorageContext.from_defaults(persist_dir=index_dir)

        index = load_index_from_storage(
            storage_context=storage_context,
            embed_model=embed_model,
        )

        retriever = index.as_retriever(similarity_top_k=top_k)

        results = retriever.retrieve(query_code)

        formatted_results = []

        for item in results:
            node = item.node

            formatted_results.append({
                "file_name": node.metadata.get("file_name"),
                "score": item.score,  # 相似度
                "code": node.get_text()  # 函数源码
            })

        return formatted_results

