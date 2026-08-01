import re
from abc import ABC
from typing import Any

from src.context_collector.promt_templates import *
from src.context_collector.tools import *
from src.util.api_requests import num_tokens_from_messages
from src.util.postprocess_data import extract_code_blocks, extract_locs_for_files
from src.util.preprocess_data import show_project_structure, extract_structure

class BaseRetriever(ABC):
    def __init__(self, namespace, target_path, structure, requirement, **kwargs):
        self.namespace = namespace
        self.structure = structure
        self.target_path = target_path
        self.requirement = requirement


class ContextRetriever(BaseRetriever):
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
        self.problem_statement = requirement_template.format(function_name=f"{target_function_name}",
                                                       file_path=self.target_path,
                                                       requirement=self.requirement)

    def _parse_output(self, content: str):
        extracted_output = re.search(r'```(?:.*?)\n(.*?)```', content, re.DOTALL).group(1)
        return extracted_output

    def _parse_output_inline(self, content: str):
        if content.count("```") % 2 != 0:
            return []
        extracted_output = re.findall(r'```(?:.*?\n)?(.*?)```', content, re.DOTALL)
        if not extracted_output:
            return []
        lines = "\n".join(extracted_output).strip().split('\n')
        return lines

    def _parse_top5_file(self, content: str) -> list[str]:
        if content.count("```") % 2 != 0:
            return []
        extracted_output = re.findall(r'```(?:.*?\n)?(.*?)```', content, re.DOTALL)
        if not extracted_output:
            return []
        lines = "\n".join(extracted_output).strip().split('\n')
        parsed_list = []
        for line in lines:
            if line.strip().endswith(".py"):
                parsed_list.append(line.strip())
        return parsed_list

    def file_localize_with_g(self, max_retry=10, mock=False):
        from src.util.model import make_model
        extracted_stucture = extract_structure(self.structure)
        all_files = get_all_of_files(extracted_stucture)
        bug_report = task_description_template.format(problem_statement=self.problem_statement,
                                                structure=show_project_structure(self.structure).strip())

        system_msg = file_system_prompt_without_tool
        guidence_msg = file_guidence_prmpt_without_tool

        user_msg = f"""
{bug_report}
{guidence_msg}
{file_summary}
"""

        message = [
            {
                "role": "system",
                "content": system_msg
            },
            {
                "role": "user",
                "content": user_msg
            }
        ]
        self.logger.info(f"prompting with message:\n{message}")
        self.logger.info("=" * 80)
        if mock:
            self.logger.info("Skipping querying model since mock=True")
            traj = {
                "prompt": message,
                "usage": {
                    "prompt_tokens": num_tokens_from_messages(message, self.model_name),
                },
            }
            return [], {"raw_output_loc": ""}, traj

        model = make_model(
            model=self.model_name,
            backend=self.backend,
            logger=self.logger,
            max_tokens=self.max_tokens,
            temperature=0,
            batch_size=1,
        )

        traj = model.codegen(message, num_samples=1)[0]
        traj["prompt"] = message
        raw_output = traj["response"]

        self.logger.info(raw_output)
        model_found_files = self._parse_top5_file(raw_output)

        import difflib
        def get_best_match(file: str, all_files: list[str], cutoff: float = 0.8) -> str:
            if file in all_files:
                return file
            matches = difflib.get_close_matches(file, all_files, n=1, cutoff=cutoff)
            return matches[0] if matches else file

        found_files = [f for f in model_found_files if f in all_files]

        # reflection to correct format
        if len(found_files) == 0:
            corrcted_tpl = format_correct_prompt.format(res=raw_output)
            formated_res = model.codegen([{"role": "user", "content": corrcted_tpl}], num_samples=1)[0]["response"]
            self.logger.info(formated_res)
            model_found_files = self._parse_top5_file(formated_res)
            found_files = [f for f in model_found_files if f in all_files]
            if len(found_files) == 0:
                found_files = [get_best_match(f, all_files) for f in model_found_files]


        import_content = ""
        _parsed_path = []
        for loc in found_files:
            if loc in _parsed_path:
                continue
            import_content += f"file: {loc}\n {get_imports_of_file(loc, extracted_stucture)}\n"
            _parsed_path.append(loc)

        reflection_result = model.codegen(
            [{"role": "user", "content": file_reflection_prompt.format(problem_statement=self.problem_statement,
                                                                       structure=show_project_structure(
                                                                           self.structure).strip(),
                                                                       import_content=import_content,
                                                                       pre_files=found_files)}],
            num_samples=1)[0]["response"]
        self.logger.info(reflection_result)
        reflection_files = self._parse_top5_file(reflection_result)
        reflection_files = [f for f in reflection_files if f in all_files]
        if len(reflection_files) == 0:
            reflection_files = [get_best_match(f, all_files) for f in reflection_files]

        return (
            reflection_files,
            {"raw_output_files": raw_output},
            traj,
        )

    def consturct_file_list(self, file: list):
        extracted_stucture = extract_structure(self.structure)
        bug_file_content = ""
        for name in file:
            class_content = get_classes_of_file(name, extracted_stucture)
            class_list = eval(get_classes_of_file(name, extracted_stucture))
            class_func_content = "[\n"
            for class_name in class_list:
                class_func = get_functions_of_class(class_name, extracted_stucture)
                class_func_content += f"{class_name}: {class_func} \n"
            class_func_content += "]"
            file_func_content = get_functions_of_file(name, extracted_stucture)
            single_file_context = f"file: {name} \n\t class: {class_content} \n\t static functions:  {file_func_content} \n\t class fucntions: {class_func_content}\n"
            bug_file_content += single_file_context
            # print(bug_file_content)
        return bug_file_content

    def localize_with_p(
            self, max_retry=10, num_k=5, file=None, mock=False
    ) -> tuple[list[str], Any, Any]:
        from src.util.model import make_model
        max_try = max_retry
        task_requirement = task_description_wo_structure_template.format(problem_statement=self.problem_statement).strip()
        system_msg = location_system_prompt.format(functions=location_tool_prompt, max_try=max_try, k=num_k)

        bug_file_content = self.consturct_file_list(file)
        model = make_model(
            model=self.model_name,
            backend=self.backend,
            logger=self.logger,
            max_tokens=self.max_tokens,
            temperature=0.0,
            batch_size=1,
        )

        init_state_prompt = init_state_prompt_template.format(file_structure=bug_file_content, requirement=self.problem_statement)
        init_msg = [
            {"role": "system", "content": "You are a helpful python expert."},
            {"role": "user", "content": init_state_prompt}
        ]

        raw_init_output = model.codegen(init_msg, num_samples=1)[0]["response"]
        visible_node_list = self._parse_output_inline(raw_init_output)
        location_guidence_msg = location_guidence_prmpt.format(bug_file_list=bug_file_content,
                                                               start_point="\n".join(visible_node_list))
        user_msg = f"""
                {task_requirement}
                {location_guidence_msg}
                """

        message = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ]

        current_tokens = num_tokens_from_messages(message, self.model_name)

        message.append({
            "role": "user",
            "content": call_function_prompt
        })

        location_summary_tokens = num_tokens_from_messages([{
            "role": "user",
            "content": location_summary.format(bug_file_list=bug_file_content, k=num_k)
        }], self.model_name) + self.max_tokens

        traj = None
        extracted_stucture = extract_structure(self.structure)

        # Seach step
        for j in range(max_try):

            if current_tokens > self.MAX_CONTEXT_LENGTH - 3 * location_summary_tokens:
                message.pop()
                break
            try:
                traj = model.codegen(message, num_samples=1)[0]
                current_tokens += traj["usage"]["completion_tokens"] + traj["usage"]["prompt_tokens"]
            except Exception as e:
                if "Tokens" in str(e):  # Check if error message indicates context length issue
                    message.pop()
                    break

            content = traj["response"]
            message.append({
                "role": "assistant",
                "content": content
            })

            self.logger.info(content)

            def filter_function_call(content):
                if "```python" in content:
                    # 使用 findall 查找所有匹配的代码块
                    code_blocks = re.findall(r'```python\s*\n?(.*?)```', content, re.DOTALL)

                    if code_blocks:
                        # 返回最后一个代码块
                        last_block = code_blocks[-1].strip()
                        # 清理代码
                        return last_block.replace("```python", "").replace("`", "").replace("'", "").replace('"', '')

                return ""

            try:
                function_call = filter_function_call(content)
                if function_call == "":
                    raise ValueError("Function call cannot be empty")
                print(f"Function call: {function_call}")
                function_name = function_call[:function_call.find('(')].strip()
                arguments = function_call[function_call.find('(') + 1:function_call.rfind(')')].strip()
                args = [arg.strip() for arg in re.split(r",\s*(?![^()]*\))", arguments)]

                # 确保参数数量不超过三个
                arg1, arg2, arg3 = (args + ['None'] * 3)[:3]
                if function_name == 'get_code_of_class':
                    function_retval = get_code_of_class(arg1, arg2, extracted_stucture)
                    candidates = [i for i in visible_node_list if arg1 in i and arg2 in i]
                elif function_name == 'get_code_of_class_function':
                    function_retval = get_code_of_class_function(arg1, arg2, arg3, extracted_stucture)
                    candidates = [i for i in visible_node_list if arg1 in i and arg2 in i and arg3 in i]
                elif function_name == 'get_code_of_file_function':
                    function_retval = get_code_of_file_function(arg1, arg2, extracted_stucture)
                    candidates = [i for i in visible_node_list if arg1 in i and arg2 in i]
                else:
                    break

                if candidates:
                    target_node = candidates[0]
                    visible_node_list.remove(target_node)
                else:
                    pass

                graph_construct_prompt = graph_construction_template.format(
                    code=function_retval,
                    import_statements=f"------{arg1}-----\n" + "\n".join(
                        get_imports_of_file(arg1, extracted_stucture)).strip(),
                )
                construct_msg = [
                    {"role": "system", "content": "You are a helpful python expert."},
                    {"role": "user", "content": graph_construct_prompt}
                ]
                raw_construct_output = model.codegen(construct_msg, num_samples=1)[0]["response"]
                additional_visible_node_list = self._parse_output_inline(raw_construct_output)
                visible_node_list = list(set(visible_node_list + additional_visible_node_list))
                message.append({"role": "user", "content": function_retval})
                # search the next function node
                message.append({
                    "role": "user",
                    "content": next_call + "\nThe candidate functions are as follows:\n" + "\n".join(visible_node_list).strip()
                })

            except Exception as e:
                print(e)
                message.append({
                    "role": "user",
                    "content": "Please call functions in the right format to get enough information for your final answer." + location_tool_prompt})

        # summary the locs
        message.append({
            "role": "user",
            "content": location_summary.format(bug_file_list=bug_file_content, k=num_k)
        })
        traj = model.codegen(message, num_samples=1)[0]
        traj["prompt"] = message
        raw_output = traj["response"]

        self.logger.info(raw_output)
        model_found_locs = extract_code_blocks(raw_output)
        model_found_locs_separated = extract_locs_for_files(
            model_found_locs, file
        )

        return (
            model_found_locs_separated,
            raw_output,
            traj,
        )

    def localize_wo_dygraph(
            self, max_retry=10, file=None, mock=False
    ) -> tuple[list[str], Any, Any]:
        from src.util.model import make_model

        bug_file_content = self.consturct_file_list(file)
        model = make_model(
            model=self.model_name,
            backend=self.backend,
            logger=self.logger,
            max_tokens=self.max_tokens,
            temperature=0.0,
            batch_size=1,
        )

        prompt = init_state_prompt_template.format(file_structure=bug_file_content, requirement=self.problem_statement) + location_summary_ablation


        message = [
            {"role": "system", "content": "You are an expert python software engineer."},
            {"role": "user", "content": prompt}
        ]

        traj = model.codegen(message, num_samples=1)[0]
        traj["prompt"] = message
        raw_output = traj["response"]

        self.logger.info(raw_output)
        model_found_locs = extract_code_blocks(raw_output)
        model_found_locs_separated = extract_locs_for_files(
            model_found_locs, file
        )

        return (
            model_found_locs_separated,
            raw_output,
            traj,
        )

