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
from context_collector.BM25ContextRetriever import BM25FunctionRetriever

from context_collector.VectorRetriever import VectorRetriever

from tqdm import tqdm

from src.generator.Generator import Generator
from src.util.preprocess_data import (
    check_contains_valid_loc,
    filter_none_python,
    filter_out_test_files,
    get_repo_structure,
)
from src.util.utils import load_jsonl, setup_logger, load_existing_namespaces, load_json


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
    start_time = time.time()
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
    retrieve_time_bm25 = time.time() - start_time

    embedding_context = None
    if args.use_embedding:
        embed_model_name = args.embed_model_name
        if args.local:
            embed_model = RLRetrieverEmbedding(
                model_path=embed_model_name,
                device="cuda"
            )
        else:
            embed_model_name = args.embed_model_name
            embed_model = OpenAILikeEmbedding(
                model_name=embed_model_name,
                api_base=os.getenv("EMED_BASE", "EMPTY"),
                api_key=os.getenv("EMED_KEY", "EMPTY")
            )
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
        flag = vector_retriever.index(embed_model)
        index_time = time.time() - start_time
        if flag == -1:
            embedding_context = None
        else:
            start_time = time.time()
            embedding_context = vector_retriever.retrieve(requirement, embed_model, top_k=args.top_n)
            retrieve_time = time.time() - start_time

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

    # 构建字典

    model_completion_res_samples, traj = gen.simple_rag_generate(
        temperature=0.7,
        num_samples=4,
        additional_context=bm25_context
    )

    model_completion_res_samples = list(set([normalize_extracted_code(i) for i in model_completion_res_samples]))

    enhanced_requirement = requirement + "\n" + "Here are some candidate code snippets:\n" + "\n----------\n".join(model_completion_res_samples)
    gen.requirement = enhanced_requirement

    start_time = time.time()
    model_completion_res, traj = gen.simple_rag_generate(
                                              temperature=args.temperature,
                                              num_samples=args.num_samples,
                                              additional_context=embedding_context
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
                        "retrieve_time": retrieve_time + retrieve_time_bm25,  # 检索时间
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
                        "retrieve_time": retrieve_time + retrieve_time_bm25,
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

def post_process_completion(completion, indent):
    lines = completion.strip().splitlines()

    # 找到函数定义行
    start = None
    for i, line in enumerate(lines):
        if line.strip().startswith("def "):
            start = i
            break
    if start is None:
        return completion.strip()

    # 提取函数体（跳过签名行）
    body_lines = lines[start + 1:]

    # 跳过空行，找到函数体第一条有效语句
    idx = 0
    while idx < len(body_lines) and not body_lines[idx].strip():
        idx += 1

    cleaned = []

    # 判断是否有顶层 docstring
    if idx < len(body_lines):
        first = body_lines[idx].lstrip()

        # 判断是否是三引号字符串
        triple = None
        if first.startswith('"""'):
            triple = '"""'
        elif first.startswith("'''"):
            triple = "'''"

        if triple:
            # 处理单行 docstring
            if first.count(triple) >= 2:
                idx += 1
            else:
                # 多行 docstring，跳到结束
                idx += 1
                while idx < len(body_lines):
                    s = body_lines[idx].strip()
                    if s.endswith(triple):
                        idx += 1
                        break
                    idx += 1

    # 此处 idx 已经跳过 docstring
    cleaned = body_lines[idx:]

    # 去除前导公共缩进
    if cleaned:
        min_indent = min(
            (len(line) - len(line.lstrip()) for line in cleaned if line.strip()),
            default=0
        )
        cleaned = [
            line[min_indent:] if len(line) >= min_indent else line
            for line in cleaned
        ]

    indent_str = ' ' * indent
    processed = '\n'.join(
        indent_str + line if line.strip() else ''
        for line in cleaned
    )

    return processed.strip('\n')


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
    parser.add_argument("--output_file", type=str, default="results_rlcoder.jsonl")
    parser.add_argument("--top_n", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num_samples", type=int, default=1)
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
        "--use_embedding", action="store_true", help="Vector RAG"
    )
    parser.add_argument(
        "--local", action="store_true", help="local model RAG"
    )
    parser.add_argument("--embed_model_name", type=str, default="Qwen/Qwen3-Embedding-8B")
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
