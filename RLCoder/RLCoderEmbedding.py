import torch
from transformers import AutoTokenizer, AutoModel
from llama_index.core.embeddings import BaseEmbedding
from pydantic import PrivateAttr


class RLRetrieverEmbedding(BaseEmbedding):

    _tokenizer: any = PrivateAttr()
    _model: any = PrivateAttr()
    _device: str = PrivateAttr()

    def __init__(self, model_path: str, device: str = "cuda", **kwargs):
        super().__init__(**kwargs)

        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._model = AutoModel.from_pretrained(model_path).to(device)
        self._model.eval()

    def _embed(self, texts):
        with torch.no_grad():
            inputs = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self._device)

            mask = inputs["input_ids"].ne(self._tokenizer.pad_token_id)
            outputs = self._model(**inputs)[0]

            sentence_embeddings = (outputs * mask.unsqueeze(-1)).sum(1) / mask.sum(-1).unsqueeze(-1)
            sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)

            return sentence_embeddings.cpu().numpy()

    def _get_query_embedding(self, query: str) -> list:
        return self._embed([query])[0].tolist()

    async def _aget_query_embedding(self, query: str) -> list:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list:
        return self._embed([text])[0].tolist()

    def _get_text_embeddings(self, texts: list) -> list:
        return self._embed(texts).tolist()
