import re
from abc import ABC

from collections import Counter

from src.generator.prompt_templates import *

from src.util.preprocess_data import get_repo_files,line_wrap_content, transfer_arb_locs_to_locs

class BaseGenerator(ABC):
    def __init__(self, namespace, target_path, structure, requirement, **kwargs):
        self.namespace = namespace
        self.structure = structure
        self.target_path = target_path
        self.requirement = requirement


class Generator(BaseGenerator):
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
        self.problem_statement = completion_requirement_template.format(function_name=target_function_name,
                                                       file_path=self.target_path,
                                                       sig=self.requirement,)

    def _parse_output(self, content: str):
        try:
            extracted_output = re.search(r'```(?:.*?)\n(.*?)```', content, re.DOTALL).group(1)
        except Exception:
            extracted_output = ""
        return extracted_output


    def generate(self, args, file_names, func_locs, temperature, num_samples, additional_context=None):
        from src.util.model import make_model

        coarse_locs = func_locs
        if not isinstance(func_locs, dict):
            return [], {}, {}

        related_context = ""
        for pred_file, locs in func_locs.items():
            related_context += f"{pred_file}\n{locs}\n"

        file_contents = get_repo_files(self.structure, file_names)
        topn_content, file_loc_intervals = construct_topn_file_context(
            coarse_locs,
            file_contents,
            self.structure,
            context_window=0,
            loc_interval=True,
            add_space=False,
            sticky_scroll=False,
            no_line_number=True,
        )


        additional_context_content = ""
        if additional_context:
            for i in additional_context:
                if i['code'] not in topn_content:
                    additional_context_content += f"### {i['file_name']}\n{i['code']}\n\n"

        if args.use_llm:
            user_msg = generation_template_simple.format(requirement=self.problem_statement,
                                              topn_content=topn_content if not additional_context else topn_content + additional_context_content)
        else:
            user_msg = generation_template_simple.format(requirement=self.problem_statement,
                                                  topn_content=additional_context_content)
        message = [
            {
                "role": "system",
                "content": "You are an expert on Python programming and software development.",
            },
            {
                "role": "user",
                "content": user_msg,
            }
        ]

        self.logger.info(f"prompting with message:\n{user_msg}")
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

    def two_step_generate(self, args, file_names, func_locs, temperature, num_samples, additional_context=None):
        from src.util.model import make_model

        coarse_locs = func_locs
        if not isinstance(func_locs, dict):
            return [], {}, {}

        related_context = ""
        for pred_file, locs in func_locs.items():
            related_context += f"{pred_file}\n{locs}\n"

        file_contents = get_repo_files(self.structure, file_names)
        topn_content, file_loc_intervals = construct_topn_file_context(
            coarse_locs,
            file_contents,
            self.structure,
            context_window=0,
            loc_interval=True,
            add_space=False,
            sticky_scroll=False,
            no_line_number=True,
        )


        additional_context_content = ""
        if additional_context:
            for i in additional_context:
                if i['code'] not in topn_content:
                    additional_context_content += f"### {i['file_name']}\n{i['code']}\n\n"

        user_msg = generation_template.format(requirement=self.problem_statement,
                                                  topn_content=additional_context_content)
        message = [
            {
                "role": "system",
                "content": "You are an expert on Python programming and software development.",
            },
            {
                "role": "user",
                "content": user_msg,
            }
        ]

        self.logger.info(f"prompting with message:\n{user_msg}")
        model = make_model(
            model=self.model_name,
            backend=self.backend,
            logger=self.logger,
            max_tokens=self.max_tokens,
            temperature=temperature,
            batch_size=num_samples,
        )

        step1_raw_output = model.codegen(message, num_samples=1)[0]["response"]
        step1_raw_code = self._parse_output(step1_raw_output)
        enhance_message = [
            {
                "role": "system",
                "content": "You are an expert on Python programming and software development.",
            },
            {
                "role": "user",
                "content": generation_refine_template.format(requirement=self.problem_statement,
                                                             initial_code=step1_raw_code,
                                                             new_context=topn_content),
            }
        ]

        self.logger.info(f"prompting with message:\n{enhance_message}")

        raw_trajs = model.codegen(enhance_message, num_samples=num_samples)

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

    def simple_rag_generate(self, temperature, num_samples, additional_context):
        from src.util.model import make_model

        additional_context_content = ""
        if additional_context:
            for i in additional_context:
                additional_context_content += f"### {i['file_name']}\n{i['code']}\n"


        user_msg = generation_template.format(requirement=self.problem_statement,
                                              topn_content=additional_context_content)

        message = [
            {
                "role": "system",
                "content": "You are an expert on Python programming and software development.",
            },
            {
                "role": "user",
                "content": user_msg,
            }
        ]

        self.logger.info(f"prompting with message:\n{user_msg}")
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


    def generate_tts(self, args, file_names, func_locs, temperature, num_samples, additional_context=None):
        from src.util.model import make_model

        coarse_locs = func_locs
        if not isinstance(func_locs, dict):
            return [], {}, {}

        related_context = ""
        for pred_file, locs in func_locs.items():
            related_context += f"{pred_file}\n{locs}\n"

        file_contents = get_repo_files(self.structure, file_names)
        topn_content, file_loc_intervals = construct_topn_file_context(
            coarse_locs,
            file_contents,
            self.structure,
            context_window=0,
            loc_interval=True,
            add_space=False,
            sticky_scroll=False,
            no_line_number=True,
        )


        additional_context_content = ""
        if additional_context:
            for i in additional_context:
                if i['code'] not in topn_content:
                    additional_context_content += f"### {i['file_name']}\n{i['code']}\n\n"

        if args.use_llm:
            user_msg = generation_template_simple.format(requirement=self.problem_statement,
                                              topn_content=topn_content if not additional_context else topn_content + additional_context_content)
        else:
            user_msg = generation_template_simple.format(requirement=self.problem_statement,
                                                  topn_content=additional_context_content)
        message = [
            {
                "role": "system",
                "content": "You are an expert on Python programming and software development.",
            },
            {
                "role": "user",
                "content": user_msg,
            }
        ]

        self.logger.info(f"prompting with message:\n{user_msg}")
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

        counter = Counter(model_completion_res)
        voted_result, count = counter.most_common(1)[0]
        return [voted_result], traj


def construct_topn_file_context(
        file_to_locs,
        file_contents,
        structure,
        context_window: int,
        loc_interval: bool = True,
        fine_grain_loc_only: bool = False,
        add_space: bool = False,
        sticky_scroll: bool = False,
        no_line_number: bool = True,
):
    """Concatenate provided locations to form a context.

    loc: {"file_name_1": ["loc_str_1"], ...}
    """
    file_loc_intervals = dict()
    topn_content = ""

    for pred_file, locs in file_to_locs.items():
        content = file_contents.get(pred_file,"")
        line_locs, context_intervals = transfer_arb_locs_to_locs(
            locs,
            structure,
            pred_file,
            context_window,
            loc_interval,
            fine_grain_loc_only,
            file_content=file_contents[pred_file] if pred_file in file_contents else "",
        )

        if len(line_locs) > 0:
            # Note that if no location is predicted, we exclude this file.
            file_loc_content = line_wrap_content(
                content,
                context_intervals,
                add_space=add_space,
                no_line_number=no_line_number,
                sticky_scroll=sticky_scroll,
            )
            topn_content += f"### {pred_file}\n{file_loc_content}\n\n\n"
            file_loc_intervals[pred_file] = context_intervals

    return topn_content, file_loc_intervals


