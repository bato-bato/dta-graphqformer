import re

MODEL_MAP = {
    # Top-tier models for G4 48GB/96GB Blackwell (Full BF16)
    "qwen2.5_32b": "Qwen/Qwen2.5-32B-Instruct",
    "qwen3_32b": "Qwen/Qwen3-32B",
    "qwen3_14b": "Qwen/Qwen3-14B",
    "qwen2.5_14b": "Qwen/Qwen2.5-14B-Instruct",
    "qwen2.5_14b_awq": "Qwen/Qwen2.5-14B-Instruct-AWQ",
    # Fast mid-size models
    "qwen3_8b": "Qwen/Qwen3-8B",
    "qwen2.5_7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen3_vl_4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen3_vl_8b": "Qwen/Qwen3-VL-8B-Instruct",
    "llama3.1_8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama3_8b": "NousResearch/Meta-Llama-3-8B-Instruct",
    "gemma2_9b": "google/gemma-2-9b-it",
    "7b_chat": "NousResearch/Llama-2-7b-chat-hf",
}


def sanitize_filename(name):
    """Sanitizes arbitrary strings to filesystem-safe filenames."""
    return re.sub(r'[\\/*?:"<>|]', '_', str(name)).strip().replace(' ', '_')


def strip_thinking_blocks(text):
    """Strips any residual <think>...</think> reasoning blocks from Qwen3 outputs."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>")[0]
    return cleaned.strip()


def load_llm_and_tokenizer(model_key, model_path, load_in_4bit=False):
    """Loads LLM and Tokenizer safely supporting AWQ, 4-bit NF4, and full BF16/FP16 with SDPA."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"🚀 Loading LLM model key: '{model_key}' -> path: '{model_path}'...")

    compute_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    is_awq = "awq" in model_key.lower() or "awq" in model_path.lower()
    attn_impl = "sdpa" if torch.cuda.is_available() else "eager"

    if is_awq:
        print("⚡ Loading with AWQ quantization mode...")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
    elif load_in_4bit:
        print(f"⚡ Loading with 4-bit BitsAndBytes NF4 quantization (compute_dtype={compute_dtype}, attn={attn_impl})...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=compute_dtype,
            attn_implementation=attn_impl,
            trust_remote_code=True,
        )
    else:
        print(f"⚡ Loading in full {compute_dtype} mode (attn={attn_impl})...")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=compute_dtype,
            attn_implementation=attn_impl,
            trust_remote_code=True,
        )

    model.eval()
    return model, tokenizer


def format_chat_prompt(tokenizer, system_prompt, user_prompt):
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        # Pass enable_thinking=False when supported (disables Qwen3 <think> traces cleanly)
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_prompt} [/INST]"


def _safe_max_input_tokens(model, tokenizer, max_new_tokens, default_cap=8192):
    model_max = getattr(model.config, "max_position_embeddings", None)
    if not isinstance(model_max, int) or model_max <= 0:
        tok_max = getattr(tokenizer, "model_max_length", default_cap)
        model_max = tok_max if isinstance(tok_max, int) and 0 < tok_max < 1_000_000 else default_cap
    return max(512, min(default_cap, model_max - max_new_tokens - 64))


def generate_chat_response(model, tokenizer, system_prompt, user_prompt, max_new_tokens=512, min_new_tokens=None):
    """
    Deterministic greedy chat generation with safe context-window truncation
    and Qwen3 non-thinking enforcement.
    """
    import torch

    prompt_text = format_chat_prompt(tokenizer, system_prompt, user_prompt)
    max_input_len = _safe_max_input_tokens(model, tokenizer, max_new_tokens)

    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_len,
    ).to(model.device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }
    if min_new_tokens is not None and min_new_tokens > 0:
        gen_kwargs["min_new_tokens"] = min_new_tokens

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    input_length = inputs.input_ids.shape[1]
    generated_tokens = outputs[0][input_length:]
    generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    generated_text = strip_thinking_blocks(generated_text)

    return (
        generated_text.split("</s>")[0]
        .split("<|im_end|>")[0]
        .split("<|eot_id|>")[0]
        .split("<|endoftext|>")[0]
        .strip()
    )
