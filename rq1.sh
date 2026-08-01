export PYTHONPATH=$PYTHONPATH:$(pwd)

# For DevEval
#export PROJECT_FILE_LOC="./repo_structures"
#export INDEX_PREFIX="./embedding_deveval"

# For CoderEval
export PROJECT_FILE_LOC="./repo_structures_CoderEval"
export INDEX_PREFIX="./embedding_codereval"

export HF_ENDPOINT=https://hf-mirror.com

export EMED_KEY=""
export EMED_BASE="http://127.0.0.1:10005/v1"

export OPENAI_API_KEY=""
export OPENAI_BASE_URL=""

models=("qwen3-coder-30b-instruct-v3")
model_names=("qwen3-coder-30b-instruct")


backend=("openai")
threads=10
dataset="CoderEval"

for i in "${!models[@]}"; do
 python src/collect.py --file_level \
                              --output_folder "results/${models[$i]}/${dataset}" \
                              --output_file "loc_file.jsonl" \
                              --num_threads ${threads} \
                              --model "${model_names[$i]}" \
                              --backend "${backend[$i]}" \
                              --dataset "${dataset}" \
                              --skip_existing
done

for i in "${!models[@]}"; do
 python src/collect.py \
   --func_level \
   --output_folder "results/${models[$i]}/${dataset}" \
   --loc_file "results/${models[$i]}/${dataset}/loc_file.jsonl" \
   --output_file "loc_func.jsonl" \
   --temperature 0.0 \
   --model "${model_names[$i]}" \
   --backend "${backend[$i]}" \
   --dataset "${dataset}" \
   --skip_existing \
   --top_n 3 \
   --max_retry 10 \
   --num_threads ${threads}
done

for i in "${!models[@]}"; do
 python src/generate.py \
   --output_folder "results/${models[$i]}/${dataset}" \
   --loc_file "results/${models[$i]}/${dataset}/loc_func.jsonl" \
   --output_file "result.jsonl" \
   --temperature 0.8 \
   --top_n 5 \
   --model "${model_names[$i]}" \
   --backend "${backend[$i]}" \
   --dataset "${dataset}" \
   --skip_existing \
   --num_threads ${threads} \
   --num_samples 5 \
   --use_embedding \
   --embed_model_name "qwen3_embedding"
done
