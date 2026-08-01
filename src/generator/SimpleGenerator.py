import re
from abc import ABC
from typing import Any

from src.generator.prompt_templates import *

from src.util.preprocess_data import get_repo_files,line_wrap_content, transfer_arb_locs_to_locs

class BaseGenerator(ABC):
    def __init__(self, namespace, requirement, **kwargs):
        self.namespace = namespace
        self.requirement = requirement


class SimpleGenerator(BaseGenerator):
    def __init__(
            self,
            namespace,
            requirement,
            model_name,
            backend,
            logger,
            **kwargs,
    ):
        super().__init__(namespace, requirement)
        self.max_tokens = 32768
        self.model_name = model_name
        self.backend = backend
        self.logger = logger

        self.MAX_CONTEXT_LENGTH = 32768 if "qwen2.5-7b" in model_name else 100000


    def _parse_output(self, content: str):
        try:
            extracted_output = re.search(r'```(?:.*?)\n(.*?)```', content, re.DOTALL).group(1)
        except Exception:
            extracted_output = ""
        return extracted_output


    def generate(self, temperature, num_samples):
        from src.util.model import make_model

        message = [
            {
                "role": "system",
                "content": "You are an expert on Python programming and software development.",
            },
            {
                "role": "user",
                "content": self.requirement,
            }
        ]

        self.logger.info(f"prompting with message:\n{message}")
        model = make_model(
            model=self.model_name,
            backend=self.backend,
            logger=self.logger,
            max_tokens=self.max_tokens,
            temperature=temperature,
            batch_size=num_samples,
        )
        raw_trajs = model.codegen(message, num_samples=num_samples)

        # Merge trajectories
        raw_outputs = [raw_traj["response"] for raw_traj in raw_trajs]
        traj = {
            "prompt": message,
            "response": raw_outputs,
            "usage": {  # merge token usage
                "completion_tokens": sum(
                    raw_traj["usage"]["completion_tokens"] for raw_traj in raw_trajs
                ),
                "prompt_tokens": sum(
                    raw_traj["usage"]["prompt_tokens"] for raw_traj in raw_trajs
                ),
            },
        }

        model_completion_res = []
        for raw_output in raw_outputs:
            completion = self._parse_output(raw_output)
            model_completion_res.append(completion)
            self.logger.info(f"completion result:\n{completion}")
            self.logger.info("*" * 80)

        return model_completion_res, traj
