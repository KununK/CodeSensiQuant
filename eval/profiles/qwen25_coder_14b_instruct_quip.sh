PROFILE_NAME="qwen25_coder_14b_instruct_quip"

# Format:
#   run_name|model|dtype|quantization
# QuIP outputs here are dense dequantized HF checkpoints for accuracy evaluation.
# Report bpw from QuIP wbits metadata rather than dense checkpoint disk size.
RUN_SPECS=(
  "qwen25-coder-14b-instruct-quip-2bit-ldlq-magicoder-dequant-eval|quant/outputs/quip/qwen-qwen2.5-coder-14b-instruct-quip-2bit-ldlq-magicoder-dequantized-hf|fp16|none"
  "qwen25-coder-14b-instruct-quip-3bit-ldlq-magicoder-dequant-eval|quant/outputs/quip/qwen-qwen2.5-coder-14b-instruct-quip-3bit-ldlq-magicoder-dequantized-hf|fp16|none"
  "qwen25-coder-14b-instruct-quip-4bit-ldlq-magicoder-dequant-eval|quant/outputs/quip/qwen-qwen2.5-coder-14b-instruct-quip-4bit-ldlq-magicoder-dequantized-hf|fp16|none"
)
