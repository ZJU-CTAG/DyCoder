export PYTHONPATH=$PYTHONPATH:$(pwd)

export PROJECT_FILE_LOC="./repo_structures_CoderEval"

export HF_ENDPOINT=https://hf-mirror.com

export EMED_KEY=""
export EMED_BASE=""

export OPENAI_API_KEY=""
export OPENAI_BASE_URL=""


models=("qwen3-coder-30b-instruct")
model_names=("qwen3-coder-30b-a3b-instruct")

export CUDA_VISIBLE_DEVICES=0

backend=("openai")
threads=30
dataset="CoderEval"


for i in "${!models[@]}"; do
 python src/co_generate.py \
   --output_folder "results/${models[$i]}/${dataset}" \
   --loc_file "results/${models[$i]}/${dataset}/loc_func.jsonl" \
   --output_file "result+bm25.jsonl" \
   --temperature 0.8 \
   --top_n 10 \
   --model "${model_names[$i]}" \
   --backend "${backend[$i]}" \
   --dataset "${dataset}" \
   --skip_existing \
   --num_threads ${threads} \
   --bm25 \
   --num_samples 5 \
   --rl_retriver "RLRetriever" \
   --align_retriver "AlignRetriever" \
   --qwen_retriver "qwen3_embedding"
done

for i in "${!models[@]}"; do
 python src/co_generate.py \
   --output_folder "results/${models[$i]}/${dataset}" \
   --loc_file "results/${models[$i]}/${dataset}/loc_func.jsonl" \
   --output_file "bm25.jsonl" \
   --temperature 0.8 \
   --top_n 10 \
   --model "${model_names[$i]}" \
   --backend "${backend[$i]}" \
   --dataset "${dataset}" \
   --skip_existing \
   --num_threads ${threads} \
   --bm25 \
   --num_samples 5 \
   --rl_retriver "RLRetriever" \
   --align_retriver "AlignRetriever" \
   --qwen_retriver "qwen3_embedding" \
   --no_llm
done

for i in "${!models[@]}"; do
  python src/co_generate.py \
    --output_folder "results/${models[$i]}/${dataset}" \
    --loc_file "results/${models[$i]}/${dataset}/loc_func.jsonl" \
    --output_file "result+rlcoder.jsonl" \
    --temperature 0.8 \
    --top_n 10 \
    --model "${model_names[$i]}" \
    --backend "${backend[$i]}" \
    --dataset "${dataset}" \
    --skip_existing \
    --num_threads ${threads} \
    --rlcoder \
    --num_samples 5 \
    --rl_retriver "RLRetriever" \
    --align_retriver "AlignRetriever" \
    --qwen_retriver "qwen3_embedding"
done

for i in "${!models[@]}"; do
  python src/co_generate.py \
    --output_folder "results/${models[$i]}/${dataset}" \
    --loc_file "results/${models[$i]}/${dataset}/loc_func.jsonl" \
    --output_file "result+aligncoder.jsonl" \
    --temperature 0.8 \
    --top_n 10 \
    --model "${model_names[$i]}" \
    --backend "${backend[$i]}" \
    --dataset "${dataset}" \
    --skip_existing \
    --num_threads ${threads} \
    --aligncoder \
    --num_samples 5 \
    --rl_retriver "RLRetriever" \
    --align_retriver "AlignRetriever" \
    --qwen_retriver "qwen3_embedding"
done
