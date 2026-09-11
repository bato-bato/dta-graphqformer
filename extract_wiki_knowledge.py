import os
import sys
import json
import re
import argparse
import urllib.request
import urllib.parse
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Model choices dictionary
MODEL_MAP = {
    "qwen2.5_14b": "Qwen/Qwen2.5-14B-Instruct",
    "qwen2.5_14b_awq": "Qwen/Qwen2.5-14B-Instruct-AWQ",
    "qwen2.5_7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen3_vl_4b": "Qwen/Qwen3-VL-4B-Instruct",
    "7b_chat": "NousResearch/Llama-2-7b-chat-hf",
    "llama3_8b": "NousResearch/Meta-Llama-3-8B-Instruct",
    "gemma2_9b": "google/gemma-2-9b-it",
}


def sanitize_filename(name):
    """Sanitizes string to be safe for filenames."""
    return re.sub(r'[\\/*?:"<>|]', '_', str(name)).strip().replace(' ', '_')


def search_wikipedia(query, lang="en", max_chars=5000, max_retries=3):
    """Searches Wikipedia using standard API with rate limit safety, custom User-Agent, and retries."""
    import time
    headers = {'User-Agent': 'VietTravelBot/1.0 (quyndhuce@gmail.com)'}
    search_url = f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(query)}&format=json"

    search_results = []
    for retry in range(max_retries):
        req = urllib.request.Request(search_url, headers=headers)
        try:
            time.sleep(0.5)  # Rate limit compliance
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                search_results = data.get('query', {}).get('search', [])
                break
        except urllib.error.HTTPError as err:
            if err.code == 429:
                tqdm.write(f"    ⚠️ Wikipedia HTTP 429 Rate Limit (Retry {retry+1}/{max_retries}). Waiting 2s...")
                time.sleep(2.0 * (retry + 1))
            else:
                break
        except Exception:
            break

    if not search_results:
        return []

    candidates = []
    for item in search_results[:3]:
        page_title = item['title']
        extract_url = f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&titles={urllib.parse.quote(page_title)}&format=json"

        for retry in range(max_retries):
            req_ext = urllib.request.Request(extract_url, headers=headers)
            try:
                time.sleep(0.5)  # Rate limit compliance
                with urllib.request.urlopen(req_ext, timeout=10) as resp_ext:
                    ext_data = json.loads(resp_ext.read().decode('utf-8'))
                    pages = ext_data.get('query', {}).get('pages', {})
                    for page_id, page_info in pages.items():
                        extract = page_info.get('extract', '').strip()
                        if extract:
                            full_text = extract[:max_chars]
                            candidates.append({
                                'title': page_title,
                                'extract': full_text,
                                'url': f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(page_title)}",
                                'lang': lang,
                                'char_count': len(full_text)
                            })
                    break
            except urllib.error.HTTPError as err:
                if err.code == 429:
                    time.sleep(2.0 * (retry + 1))
                else:
                    break
            except Exception:
                break

    return candidates


def load_llm_and_tokenizer(model_key, model_path, load_in_4bit=False):
    """Loads LLM and Tokenizer safely supporting AWQ, 4-bit, and 16-bit models."""
    print(f"🚀 Loading LLM model key: '{model_key}' -> path: '{model_path}'...")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    is_awq = "awq" in model_key.lower() or "awq" in model_path.lower()

    if is_awq:
        print("⚡ Loading with AWQ quantization mode...")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
    elif load_in_4bit:
        print("⚡ Loading with 4-bit BitsAndBytes quantization mode...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
    else:
        print("⚡ Loading in 16-bit FP16 mode...")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )

    model.eval()
    return model, tokenizer


def verify_wikipedia_article_with_llm(model, tokenizer, node, wiki_candidate, parent_node=None):
    """Verifies if the Wikipedia article candidate matches the target node entity in the context of its parent node using title heuristics and LLM."""
    node_name = str(node.get("name", "")).strip().lower()
    node_name_vi = str(node.get("name_vi", "")).strip().lower()
    cand_title = str(wiki_candidate['title']).strip().lower()

    parent_name = str(parent_node.get("name", "")).strip().lower() if parent_node else ""
    parent_name_vi = str(parent_node.get("name_vi", "")).strip().lower() if parent_node else ""

    # Generic short names that require parent context verification
    GENERIC_WORDS = {
        "pottery", "làm gốm", "đồ gốm", "pottery making", "museum", "bảo tàng",
        "square", "quảng trường", "communal house", "đình", "đình làng", "pagoda",
        "chùa", "temple", "đền", "park", "công viên", "lake", "hồ", "street", "phố"
    }

    is_generic = node_name in GENERIC_WORDS or node_name_vi in GENERIC_WORDS or len(node_name) <= 4

    # 1. Exact and partial title matching heuristics (for non-generic names)
    if not is_generic:
        if node_name and (cand_title == node_name or cand_title.startswith(f"{node_name} ") or f"({node_name})" in cand_title):
            return True
        if node_name_vi and (cand_title == node_name_vi or cand_title.startswith(f"{node_name_vi} ") or f"({node_name_vi})" in cand_title):
            return True
        if node_name and len(node_name) > 4 and node_name in cand_title:
            return True
        if node_name_vi and len(node_name_vi) > 4 and node_name_vi in cand_title:
            return True

    # Parent context string
    p_name_str = parent_node.get('name', '') if parent_node else ''
    p_name_vi_str = parent_node.get('name_vi', '') if parent_node else ''
    if p_name_str or p_name_vi_str:
        parent_context_str = f"Parent Location/Entity: '{p_name_str}' ({p_name_vi_str})"
    else:
        parent_context_str = "Parent Location/Entity: Vietnam"

    # 2. LLM Verification Prompt with Parent Context
    node_desc = node.get("description", "") or node.get("description_vi", "")
    system_prompt = "You are a strict hierarchical data verification assistant."
    user_prompt = f"""Target Entity:
Name: {node.get('name')} (Vietnamese: {node.get('name_vi')})
{parent_context_str}
Context Description: {node_desc[:300]}

Wikipedia Article Candidate:
Title: {wiki_candidate['title']}
Extract Snippet: {wiki_candidate['extract'][:600]}

Task: Determine if this Wikipedia article is SPECIFICALLY about '{node.get('name')}' within the context of '{p_name_str if p_name_str else 'Vietnam'}'.
Answer ONLY 'YES' if it matches this specific entity/location, or 'NO' if it is a different generic topic or unrelated entity.

Answer (YES or NO):"""

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt_text = f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_prompt} [/INST]"

    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True
        )

    input_len = inputs.input_ids.shape[1]
    response = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip().upper()
    return "YES" in response


def synthesize_wikipedia_prose_with_llm(model, tokenizer, node_name, wiki_extract, source_lang="en", max_new_tokens=768):
    """Synthesizes and normalizes full Wikipedia extract (EN or VI) into clean English narrative prose strictly without hallucinating extra info."""
    system_prompt = (
        "You are a meticulous translator and text normalization assistant. "
        "You synthesize and translate text strictly based on provided source material without adding any outside facts or hallucinations."
    )

    if source_lang == "vi":
        user_prompt = f"""You are provided with verified VIETNAMESE Wikipedia text about the entity '{node_name}'.

[VERIFIED VIETNAMESE WIKIPEDIA TEXT]
{wiki_extract}

[STRICT INSTRUCTIONS FOR TRANSLATION & SYNTHESIS]
1. Translate and synthesize the Vietnamese text above into a comprehensive, fluent, fact-dense ENGLISH NARRATIVE PROSE (văn xuôi).
2. STRICT FAITHFUL TRANSLATION: Use ONLY facts present in the provided Vietnamese Wikipedia text. Do NOT add, infer, or fabricate any outside facts or unmentioned information.
3. FORMAT: Write strictly in continuous narrative prose. Do NOT use bullet points, list items, or raw code notation.
4. ENTITY CLARITY: Always use the explicit entity name '{node_name}' instead of vague pronouns.
5. LANGUAGE: Output MUST be entirely in ENGLISH.

[NORMALIZED ENGLISH PROSE OUTPUT]:"""
    else:
        user_prompt = f"""You are provided with verified ENGLISH Wikipedia text about the entity '{node_name}'.

[VERIFIED ENGLISH WIKIPEDIA TEXT]
{wiki_extract}

[STRICT INSTRUCTIONS]
1. Write a comprehensive, fluent, fact-dense ENGLISH NARRATIVE PROSE (văn xuôi) text synthesizing the Wikipedia information above.
2. STRICT GROUNDING: Use ONLY the facts present in the provided Wikipedia text. Do NOT add, infer, or fabricate any outside information or unmentioned facts.
3. FORMAT: Write strictly in continuous narrative prose. Do NOT use bullet points, list items, or raw code notation.
4. ENTITY CLARITY: Always use the explicit entity name '{node_name}' instead of vague pronouns.
5. LANGUAGE: Output MUST be entirely in ENGLISH.

[NORMALIZED ENGLISH PROSE OUTPUT]:"""

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt_text = f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_prompt} [/INST]"

    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=30,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True
        )

    input_len = inputs.input_ids.shape[1]
    generated_text = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()

    generated_text = (
        generated_text.split("</s>")[0]
        .split("<|im_end|>")[0]
        .split("<|endoftext|>")[0]
        .strip()
    )
    return generated_text


def main():
    parser = argparse.ArgumentParser(description="Search Wikipedia, Verify with LLM, and Synthesize Normalized English Prose.")
    parser.add_argument("--json_input", type=str, default="kb_full_export_2026-08-23.json", help="Input KB export JSON file")
    parser.add_argument("--llm_model", type=str, default="qwen2.5_14b", choices=list(MODEL_MAP.keys()), help="LLM model key to use")
    parser.add_argument("--custom_model_path", type=str, default="", help="Custom HuggingFace model path override")
    parser.add_argument("--output_dir", type=str, default="extracted_knowledge_wiki", help="Base output directory for Wikipedia knowledge")
    parser.add_argument("--load_in_4bit", action="store_true", help="Load model in 4-bit quantization")
    parser.add_argument("--max_new_tokens", type=int, default=768, help="Max new tokens per node synthesis")
    parser.add_argument("--max_wiki_chars", type=int, default=5000, help="Max Wikipedia article characters to fetch per node")
    args = parser.parse_args()

    model_path = args.custom_model_path if args.custom_model_path else MODEL_MAP[args.llm_model]
    model_key = args.llm_model if not args.custom_model_path else sanitize_filename(args.custom_model_path.split('/')[-1])

    model_output_dir = os.path.join(args.output_dir, model_key)
    os.makedirs(model_output_dir, exist_ok=True)

    consolidated_json_path = os.path.join(args.output_dir, f"{model_key}_wiki_knowledge_all_nodes.json")

    if not os.path.exists(args.json_input):
        print(f"❌ Error: Input JSON file '{args.json_input}' not found!")
        sys.exit(1)

    print(f"📄 Loading KB dataset from '{args.json_input}'...")
    with open(args.json_input, "r", encoding="utf-8") as f:
        kb_data = json.load(f)

    nodes = kb_data.get("nodes_flat", [])
    total_nodes = len(nodes)
    print(f"📊 Found {total_nodes} nodes in total.")

    # Build ID lookup map for parent nodes
    id_to_node = {n.get("id"): n for n in nodes if n.get("id")}

    model, tokenizer = load_llm_and_tokenizer(model_key, model_path, load_in_4bit=args.load_in_4bit)

    all_nodes_wiki_knowledge = []
    skipped_count = 0
    success_count = 0
    not_found_count = 0

    print(f"\n🌐 Starting Wikipedia search, verification, and synthesis for {total_nodes} nodes...")
    pbar = tqdm(nodes, desc=f"Wikipedia Extract [{model_key}]")
    for idx, node in enumerate(pbar):
        kb_id = node.get("kb_id") or node.get("id") or f"node_{idx}"
        safe_kb_id = sanitize_filename(kb_id)
        txt_filename = f"{safe_kb_id}.txt"
        txt_filepath = os.path.join(model_output_dir, txt_filename)

        node_name = node.get("name", "")
        node_name_vi = node.get("name_vi", "")

        # Parent Node Context Lookup
        parent_id = node.get("parent_id")
        parent_node = id_to_node.get(parent_id, {}) if parent_id else {}
        parent_name = parent_node.get("name", "")
        parent_name_vi = parent_node.get("name_vi", "")

        parent_info_str = f" [Parent: {parent_name}]" if parent_name else ""
        tqdm.write(f"\n[{idx + 1}/{total_nodes}] 📌 Processing Node: '{node_name}' ({node_name_vi}){parent_info_str} [ID: {kb_id}]")

        # Check if already processed (Resume Logic)
        if os.path.exists(txt_filepath) and os.path.getsize(txt_filepath) > 20:
            with open(txt_filepath, "r", encoding="utf-8") as f_exist:
                wiki_prose = f_exist.read().strip()
            skipped_count += 1
            source_url = "Resumed from existing file"
            wiki_title = "Resumed"
            tqdm.write(f"  ⏩ Resumed (Skipped - TXT file already exists: {txt_filepath})")
        else:
            verified_candidate = None

            # Parent-Aware Search Queries Pipeline
            search_queries = []
            if parent_name and node_name:
                search_queries.append((f"{node_name} {parent_name}", "en"))
            if parent_name_vi and node_name_vi:
                search_queries.append((f"{node_name_vi} {parent_name_vi}", "vi"))
            if node_name:
                search_queries.append((node_name, "en"))
            if node_name_vi:
                search_queries.append((node_name_vi, "vi"))
            if node_name_vi:
                search_queries.append((f"{node_name_vi} Việt Nam", "vi"))

            for q_idx, (q_str, q_lang) in enumerate(search_queries):
                tqdm.write(f"  🔍 [Stage {q_idx+1}] Searching Wikipedia ({q_lang.upper()}) for '{q_str}'...")
                cands = search_wikipedia(q_str, lang=q_lang, max_chars=args.max_wiki_chars)
                for cand in cands:
                    if verify_wikipedia_article_with_llm(model, tokenizer, node, cand, parent_node=parent_node):
                        verified_candidate = cand
                        tqdm.write(f"  ✅ [Stage {q_idx+1}] Verified Match: '{cand['title']}' ({cand['url']})")
                        break
                if verified_candidate:
                    break

            if verified_candidate:
                wiki_title = verified_candidate['title']
                source_url = verified_candidate['url']
                raw_extract = verified_candidate['extract']

                tqdm.write(f"  📝 Synthesizing & Normalizing {verified_candidate['char_count']} chars from Wikipedia ({verified_candidate['lang'].upper()}) with LLM [{model_key}]...")
                wiki_prose = synthesize_wikipedia_prose_with_llm(
                    model, tokenizer, node_name, raw_extract, source_lang=verified_candidate['lang'], max_new_tokens=args.max_new_tokens
                )

                with open(txt_filepath, "w", encoding="utf-8") as f_out:
                    f_out.write(f"Source URL: {source_url}\nArticle Title: {wiki_title}\n\n{wiki_prose}")
                success_count += 1
                tqdm.write(f"  💾 Saved output to '{txt_filepath}' ({len(wiki_prose)} chars)")
            else:
                wiki_prose = ""
                wiki_title = None
                source_url = None
                not_found_count += 1
                tqdm.write(f"  ⚠️ Skipped node: No verified Wikipedia article found.")

        node_record = {
            "index": idx,
            "id": node.get("id"),
            "kb_id": kb_id,
            "name": node.get("name"),
            "name_vi": node.get("name_vi"),
            "wiki_title": wiki_title,
            "wiki_url": source_url,
            "llm_model": model_key,
            "wiki_knowledge_en": wiki_prose
        }
        all_nodes_wiki_knowledge.append(node_record)

    # Save consolidated JSON file
    print(f"\n💾 Saving consolidated Wikipedia knowledge JSON to '{consolidated_json_path}'...")
    with open(consolidated_json_path, "w", encoding="utf-8") as f_json:
        json.dump({
            "export_info": kb_data.get("export_info", {}),
            "llm_model": model_key,
            "total_nodes": len(all_nodes_wiki_knowledge),
            "nodes_wiki_knowledge": all_nodes_wiki_knowledge
        }, f_json, ensure_ascii=False, indent=2)

    print(f"\n✅ ==================== WIKIPEDIA EXTRACTION COMPLETED ====================")
    print(f"✅ LLM Model             : {model_key}")
    print(f"📁 Wiki TXT Directory    : {model_output_dir}")
    print(f"📄 Consolidated JSON     : {consolidated_json_path}")
    print(f"⏩ Skipped (Resumed)     : {skipped_count} nodes")
    print(f"✨ Successfully Extracted : {success_count} nodes")
    print(f"⚠️ Wiki Not Found/Matched : {not_found_count} nodes")
    print(f"=========================================================================\n")


if __name__ == "__main__":
    main()
