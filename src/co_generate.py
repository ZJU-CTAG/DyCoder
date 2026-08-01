import argparse
import concurrent.futures
import json
import re
import textwrap
import os
import time
from multiprocessing import Lock, Manager

from llama_index.embeddings.openai_like import OpenAILikeEmbedding

from RLCoder.RLCoderEmbedding import RLRetrieverEmbedding
from context_collector.VectorRetriever import VectorRetriever

from tqdm import tqdm

from src.context_collector.BM25ContextRetriever import BM25FunctionRetriever
from src.generator.Generator import Generator
from src.util.preprocess_data import (
    check_contains_valid_loc,
    filter_none_python,
    filter_out_test_files,
    get_repo_structure,
)
from src.util.utils import load_jsonl, setup_logger, load_existing_namespaces, load_json
import tokenize
from io import BytesIO


def generate_instance(
    bug, args, bench_data, prompt_elements, existing_instance_ids, write_lock=None
):
    if args.dataset == "DevEval":
        namespace = bug["namespace"]
        elements = [x for x in prompt_elements if x["namespace"] == namespace][0]
        completion_path = bug["completion_path"]
        project_path = bug["project_path"]
        requirement = elements["input_code"]
        class_name = elements["class_name"]
        function_name = elements["function_name"]
        target_path = completion_path.replace(project_path, "")
        target_function_name = f"{class_name}:{function_name}" if class_name else function_name,

    elif args.dataset == "CoderEval":
        namespace = bug["_id"]
        elements = [x for x in prompt_elements if x["question_id"] == namespace][0]
        requirement = elements["input"]
        target_path = bug["file_path"]
        target_function_name = f"{bug['package']}.{bug['name']}"

    else:
        exit(-2)

    log_file = os.path.join(
        args.output_folder, "generation_logs", f"{namespace}.log"
    )
    if args.target_id is not None:
        if args.target_id != bug["namespace"]:
            return

    logger = setup_logger(log_file)
    logger.info(f"Processing bug {namespace}")

    if namespace in existing_instance_ids:
        logger.info(f"Skipping existing namespace: {namespace}")
        return

    structure = get_repo_structure(
        namespace
    )

    logger.info(f"================ collecting {namespace} ================")


    filter_none_python(structure)  # some basic filtering steps
    filter_out_test_files(structure)

    index_time = 0
    retrieve_time = 0
    model_list = []
    index_prefix_list = []
    if args.qwen_embed:
        qwen_embed = OpenAILikeEmbedding(
            model_name=args.qwen_retriver,
            api_base=os.getenv("EMED_BASE", "EMPTY"),
            api_key=os.getenv("EMED_KEY", "EMPTY")
        )
        model_list.append(qwen_embed)
        index_prefix_list.append("./embedding_codereval")

    if args.rlcoder:
        rl_coder = RLRetrieverEmbedding(
            model_path=args.rl_retriver,
            device="cuda"
        )
        model_list.append(rl_coder)
        index_prefix_list.append("./embedding_rlcoder")
    if args.aligncoder:
        align_coder = RLRetrieverEmbedding(
            model_path=args.align_retriver,
            device="cuda"
        )
        model_list.append(align_coder)
        index_prefix_list.append("./embedding_aligncoder")

    embedding_context_list = []

    for embed_model, index_prefix in zip(model_list, index_prefix_list):
        vector_retriever = VectorRetriever(
            namespace,
            target_path,
            structure,
            requirement,
            target_function_name,
            args.model,
            args.backend,
            logger,
        )
        start_time = time.time()
        flag = vector_retriever.index(embed_model, index_prefix=index_prefix)
        index_time = time.time() - start_time

        if flag == -1:
            embedding_context = None
        else:
            start_time = time.time()
            embedding_context = vector_retriever.retrieve(requirement, embed_model, top_k=args.top_n, index_prefix=index_prefix)
            retrieve_time = time.time() - start_time

            embedding_context_list.extend(embedding_context)

    if args.bm25:

        bm25_retriever = BM25FunctionRetriever(
            namespace,
            target_path,
            structure,
            requirement,
            target_function_name,
            args.model,
            args.backend,
            logger,
        )
        bm25_context = bm25_retriever.retrieve(requirement)

        embedding_context_list.extend(bm25_context)

    def deduplicate_by_code(results):
        seen = set()
        unique_results = []

        for item in results:
            code_text = item.get("code", "").strip()

            if code_text in seen:
                continue

            seen.add(code_text)
            unique_results.append(item)

        return unique_results

    embedding_context_list = deduplicate_by_code(embedding_context_list)

    gen = Generator(
        namespace,
        target_path,
        structure,
        requirement,
        target_function_name,
        args.model,
        args.backend,
        logger,
    )

    def load_file_func(output_file, namespace=None):
        file_locations = []
        func_locations = []

        with open(output_file, "r") as f:
            for line in f:
                data = json.loads(line)
                if data.get("namespace") == namespace:
                    file_locations = data.get("found_files", [])
                    func_locations = data.get("found_related_locs", {})
                    break  # 找到匹配的 instance_id 后退出循环

        return file_locations, func_locations

    pred_files, found_related_locs = load_file_func(args.loc_file, namespace=namespace)
    if not isinstance(found_related_locs, dict):
        return
    # 构建字典

    if args.two_step:
        start_time = time.time()
        model_completion_res, traj = gen.two_step_generate(args=args,
                                                  file_names=pred_files,
                                                  func_locs=found_related_locs,
                                                  temperature=args.temperature,
                                                  num_samples=args.num_samples,
                                                  additional_context=embedding_context_list
                                                  )
        generate_time = time.time() - start_time
    elif args.tts:
        start_time = time.time()
        model_completion_res, traj = gen.generate_tts(args=args,
                                                           file_names=pred_files,
                                                           func_locs=found_related_locs,
                                                           temperature=args.temperature,
                                                           num_samples=args.num_samples,
                                                           additional_context=embedding_context_list
                                                           )
        generate_time = time.time() - start_time
    else:
        start_time = time.time()
        model_completion_res, traj = gen.generate(args=args,
                                              file_names=pred_files,
                                              func_locs=found_related_locs,
                                              temperature=args.temperature,
                                              num_samples=args.num_samples,
                                              additional_context=embedding_context_list
                                              )
        generate_time = time.time() - start_time

    if args.dataset == "DevEval":
        indent = bug["indent"]
        if write_lock is not None:
            write_lock.acquire()
        with open(args.output_file.replace(".jsonl","_trajs.jsonl"), "a") as f:
            f.write(
                json.dumps(
                    {
                        "namespace": namespace,
                        "traj": traj,
                        "index_time": index_time,  # 索引时间
                        "retrieve_time": retrieve_time,  # 检索时间
                        "generate_time": generate_time,  # 生成时间
                    }
                )
                + "\n"
            )
        if write_lock is not None:
            write_lock.release()
        for completion in model_completion_res:
            cpt = post_process_completion(completion, indent)
            if write_lock is not None:
                write_lock.acquire()
            with open(args.output_file, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "namespace": namespace,
                            "completion": cpt,
                        }
                    )
                    + "\n"
                )
            if write_lock is not None:
                write_lock.release()
    else:
        if write_lock is not None:
            write_lock.acquire()
        with open(args.output_file.replace(".jsonl","_trajs.jsonl"), "a") as f:
            f.write(
                json.dumps(
                    {
                        "_id": namespace,
                        "traj": traj,
                        "index_time": index_time,
                        "retrieve_time": retrieve_time,
                        "generate_time": generate_time,
                    }
                )
                + "\n"
            )
        if write_lock is not None:
            write_lock.release()
        if write_lock is not None:
            write_lock.acquire()
        with open(args.output_file, "a") as f:
            f.write(
                json.dumps(
                    {
                        "_id": namespace,
                        "generate_results": [normalize_extracted_code(i) for i in model_completion_res],
                    }
                )
                + "\n"
            )
        if write_lock is not None:
            write_lock.release()

def post_process_completion(completion: str, indent: int) -> str:
    if not completion or not completion.strip():
        return ""

    # 统一 tab -> 空格
    completion = completion.replace('\t', '    ').strip("\n")

    lines = completion.splitlines()

    # 先粗找 def 行
    start = None
    for i, line in enumerate(lines):
        if line.strip().startswith("def "):
            start = i
            break

    # 如果没有 def，就整体当函数体处理
    if start is None:
        # 找公共缩进
        min_indent = min(
            (len(l) - len(l.lstrip()) for l in lines if l.strip()),
            default=0
        )
        cleaned = [l[min_indent:] for l in lines]
        indent_str = " " * indent
        return "\n".join(
            indent_str + l if l.strip() else ""
            for l in cleaned
        ).strip("\n")

    # 从 def 开始往后进行 tokenize 解析
    code = "\n".join(lines[start:])

    try:
        tokens = list(tokenize.tokenize(BytesIO(code.encode("utf-8")).readline))[1:]
    except Exception:
        return completion.strip()

    indents = 0
    start_line = None
    end_line = None
    docstring_skipped = False
    find_func = False
    seen_indent = False

    for token in tokens:
        # 找到 def
        if token.type == tokenize.NAME and token.string == "def":
            find_func = True

        # 第一个 INDENT，说明进入函数体
        elif find_func and token.type == tokenize.INDENT:
            indents += 1
            if not seen_indent:
                start_line = token.start[0] - 1
                seen_indent = True

        # 识别并跳过 docstring
        elif seen_indent and not docstring_skipped and token.type == tokenize.STRING:
            if token.start[0] == start_line + 1:
                docstring_skipped = True
                continue

        # DEDENT 回到 0 说明函数结束
        elif find_func and token.type == tokenize.DEDENT:
            indents -= 1
            if indents == 0:
                end_line = token.start[0] - 1
                break

    # 获取函数体
    if start_line is None:
        return ""

    function_lines = code.splitlines()[start_line:end_line]

    # 去公共前导缩进
    min_indent = min(
        (len(l) - len(l.lstrip()) for l in function_lines if l.strip()),
        default=0
    )

    function_lines = [l[min_indent:] if len(l) >= min_indent else l
                      for l in function_lines]

    indent_str = " " * indent
    processed = "\n".join(
        indent_str + l if l.strip() else ""
        for l in function_lines
    )

    return processed.strip("\n")

def normalize_extracted_code(code: str, indent_size: int = 0) -> str:

    code = code.replace('\t', ' ' * indent_size)

    if re.search(r'```.*?\n.*\n```', code, re.DOTALL):
        code = re.findall(r'```.*?\n(.*)\n```', code, re.DOTALL)[-1]

    lines = code.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    if not lines:
        return ''

    min_spaces = None
    for line in lines:
        if line.strip():
            spaces = len(line) - len(line.lstrip())
            if min_spaces is None or spaces < min_spaces:
                min_spaces = spaces

    if min_spaces is None:
        min_spaces = 0

    trimmed_lines = [line[min_spaces:] if len(line) > min_spaces else '' for line in lines]

    indent = ' ' * indent_size
    normalized_code = '\n'.join(
        indent + line if line.strip() else ''
        for line in trimmed_lines
    )

    return textwrap.dedent(normalized_code)


def start_gen(args):

    if args.dataset == "DevEval":
        bench_data = load_jsonl("./benchmark/DevEval/data.jsonl")
        prompt_elements = load_jsonl("./benchmark/DevEval/LM_prompt_elements.jsonl")
    elif args.dataset == "CoderEval":
        bench_data = load_json("./benchmark/CoderEval/codereval.json")
        prompt_elements = load_jsonl("./benchmark/CoderEval/codereval.jsonl")
    else:
        exit(-1)

    existing_instance_ids = (
        load_existing_namespaces(args.output_file) if args.skip_existing else set()
    )

    if args.num_threads == 1:
        for bug in tqdm(bench_data, colour="MAGENTA"):
            generate_instance(
                bug, args, bench_data, prompt_elements, existing_instance_ids
            )
    else:
        with Manager() as manager:
            write_lock = manager.Lock()
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=args.num_threads
            ) as executor:
                futures = [
                    executor.submit(
                        generate_instance,
                        bug,
                        args,
                        bench_data,
                        prompt_elements,
                        existing_instance_ids,
                        write_lock,
                    )
                    for bug in bench_data
                ]
                for future in tqdm(
                    concurrent.futures.as_completed(futures),
                    total=len(bench_data),
                    colour="MAGENTA",
                ):
                    future.result()


def check_valid_args(args):
    assert (
        not os.path.exists(args.output_file) or args.skip_existing
    ), "Output file already exists and not set to skip existing localizations"





def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--output_folder", type=str, required=True)
    parser.add_argument("--output_file", type=str, default="results.jsonl")
    parser.add_argument("--loc_file", type=str, default="loc_outputs_func.jsonl")
    parser.add_argument("--top_n", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--no_llm", dest="use_llm", action="store_false")
    parser.set_defaults(use_llm=True)
    parser.add_argument(
        "--num_threads",
        type=int,
        default=1,
        help="Number of threads to use for creating API requests",
    )
    parser.add_argument("--target_id", type=str)
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip localization of instance id's which already contain a localization in the output file.",
    )
    parser.add_argument(
        "--mock", action="store_true", help="Mock run to compute prompt tokens."
    )
    parser.add_argument(
        "--two_step", action="store_true", help="two step generation"
    )
    parser.add_argument(
        "--tts", action="store_true", help="Test Time Scalinga"
    )
    parser.add_argument("--rl_retriver", type=str, default="")
    parser.add_argument("--align_retriver", type=str, default="")
    parser.add_argument("--qwen_retriver", type=str, default="")
    parser.add_argument("--rlcoder", action="store_true")
    parser.add_argument("--aligncoder", action="store_true")
    parser.add_argument("--bm25", action="store_true")
    parser.add_argument("--qwen_embed", action="store_true")
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-2024-05-13",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="openai",
        choices=["openai", "deepseek", "anthropic", "claude"],
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="DevEval",
        help="Current supported dataset for evaluation",
    )

    args = parser.parse_args()
    args.output_file = os.path.join(args.output_folder, args.output_file)
    check_valid_args(args)

    os.makedirs(os.path.join(args.output_folder, "generation_logs"), exist_ok=True)
    os.makedirs(args.output_folder, exist_ok=True)

    # write the arguments
    with open(f"{args.output_folder}/args.json", "w") as f:
        json.dump(vars(args), f, indent=4)


    start_gen(args)


if __name__ == "__main__":
    main()
