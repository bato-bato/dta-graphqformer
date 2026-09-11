import os
import sys
import json
import re
import argparse
import urllib.request
import urllib.parse
import time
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


SKIP_DOMAINS = [
    'bing.com', 'microsoft.com', 'live.com', 'msn.com', 'google.com', 'facebook.com', 'youtube.com', 'wikipedia.org', 'instagram.com', 'tiktok.com',
    'dienmayxanh.com', 'dienmaycholon.com', 'meta.vn', 'shopee.vn', 'lazada.vn', 'tiki.vn', 'cellphones.com.vn', 'fptshop.com.vn', 'panasonic.com',
    'samsung.com', 'canva.com', 'picsart.com', 'autodraw.com', 'draw.chat', 'wigglypaint.com', 'adobe.com', 'github.com', 'zhihu.com', 'mogi.vn',
    'batdongsan.com.vn', 'sachgiai.com', 'tinhte.vn', 'voz.vn', 'ibispaint.com', 'tomau.vn', 'websosanh.vn', 'hc.com.vn', 'bluestone.com.vn',
    'modrinth.com', 'curseforge.com', 'glasgowshops.com', 'streetlist.co.uk', 'wikiwand.com', 'reddit.com', 'office.com', 'axisbank.com',
    'pinterest.com', 'meta.com', 'accor.com', 'stackexchange.com', 'disaportal.gsi.go.jp', '52pojie.cn', 'chatgpt.com', 'openai.com', 'ups.com'
]

USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36'
]


def search_web_bing(query, max_results=5, max_retries=2, request_delay=1.5):
    """Searches web using Bing Desktop HTML search interface with Base64 & Cite link decoding."""
    clean_urls = []
    clean_q = re.sub(r'[\"\“\”\:\:]', ' ', str(query)).strip()
    clean_q = re.sub(r'\s+', ' ', clean_q)

    for retry in range(max_retries):
        headers = {
            'User-Agent': USER_AGENTS[(retry + int(time.time())) % len(USER_AGENTS)],
            'Accept-Language': 'vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7',
            'Cookie': 'SRCHHPGUSR=SRCHLANG=vi; _EDGE_S=mkt=vi-vn'
        }
        url = f'https://www.bing.com/search?q={urllib.parse.quote(clean_q)}&setlang=vi'
        try:
            time.sleep(request_delay)
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                html = resp.read().decode('utf-8', errors='ignore')

                # Extract organic b_algo blocks only to prevent ad pollution
                algo_blocks = re.findall(r'<li class=\"b_algo\"[^>]*>(.*?)</li>', html, flags=re.DOTALL)
                target_blocks = algo_blocks if algo_blocks else [html]

                for block in target_blocks:
                    # 1. Base64 u=a1... decoding
                    u_params = re.findall(r'&amp;u=a1([a-zA-Z0-9_\-\+\/]+)', block)
                    for b64 in u_params:
                        try:
                            b64_fixed = b64.replace('-', '+').replace('_', '/')
                            b64_pad = b64_fixed + '=' * (-len(b64_fixed) % 4)
                            u = base64.b64decode(b64_pad).decode('utf-8', errors='ignore')
                            if u.startswith('http'):
                                domain = urllib.parse.urlparse(u).netloc.lower()
                                if any(tld in domain for tld in ['.vn', '.com', '.org', '.net', '.edu', '.gov']):
                                    if not any(skip in domain for skip in SKIP_DOMAINS):
                                        if u not in clean_urls:
                                            clean_urls.append(u)
                        except Exception:
                            pass

                    # 2. Cite tag extraction fallback
                    cites = re.findall(r'<cite>([^<]+)</cite>', block)
                    for c in cites:
                        c_clean = re.sub(r'<[^>]+>', '', c)
                        c_clean = re.sub(r'\s*›\s*', '/', c_clean).strip()
                        c_clean = re.sub(r'\s+.*', '', c_clean)
                        if not c_clean.startswith('http'):
                            c_clean = 'https://' + c_clean
                        domain = urllib.parse.urlparse(c_clean).netloc.lower()
                        if any(tld in domain for tld in ['.vn', '.com', '.org', '.net', '.edu', '.gov']):
                            if not any(skip in domain for skip in SKIP_DOMAINS):
                                if c_clean not in clean_urls:
                                    clean_urls.append(c_clean)

                    if len(clean_urls) >= max_results:
                        break

            if clean_urls:
                return clean_urls
        except Exception:
            time.sleep(request_delay * 1.5)

    return clean_urls


def search_web_ddg(query, max_results=5, max_retries=2, request_delay=1.5):
    """Robust DuckDuckGo web search with User-Agent rotation and DuckDuckGo Lite fallback."""
    clean_urls = []
    clean_q = re.sub(r'[\"\“\”\:\:]', ' ', str(query)).strip()
    clean_q = re.sub(r'\s+', ' ', clean_q)

    # 1. Try DuckDuckGo HTML POST
    for retry in range(max_retries):
        headers = {
            'User-Agent': USER_AGENTS[(retry + int(time.time())) % len(USER_AGENTS)],
            'Content-Type': 'application/x-www-form-urlencoded'
        }
        search_url = 'https://html.duckduckgo.com/html/'
        data = urllib.parse.urlencode({'q': clean_q}).encode('utf-8')
        try:
            time.sleep(request_delay)
            req = urllib.request.Request(search_url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                html = resp.read().decode('utf-8', errors='ignore')
                raw_links = re.findall(r'class=\"result__url\" href=\"([^\"]+)\"', html)
                for link in raw_links:
                    match = re.search(r'uddg=([^&]+)', link)
                    target_url = urllib.parse.unquote(match.group(1)) if match else link
                    domain = urllib.parse.urlparse(target_url).netloc.lower()
                    if not any(skip_dom in domain for skip_dom in SKIP_DOMAINS):
                        if target_url not in clean_urls:
                            clean_urls.append(target_url)
                    if len(clean_urls) >= max_results:
                        break
            if clean_urls:
                return clean_urls
        except Exception:
            time.sleep(request_delay * 1.5)

    return clean_urls


SERPAPI_CACHE_FILE = "serpapi_cache.json"


def load_serpapi_cache():
    if os.path.exists(SERPAPI_CACHE_FILE):
        try:
            with open(SERPAPI_CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_serpapi_cache(cache):
    try:
        with open(SERPAPI_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"  ⚠️ Warning: Failed to save SerpApi cache: {e}")


def search_web_serpapi(query, api_key, max_results=8, max_retries=3, timeout=30):
    """Searches Google via SerpApi JSON service with retry backoff and persistent disk caching to conserve credits."""
    clean_urls = []
    clean_q = re.sub(r'[\"\“\”\:\:]', ' ', str(query)).strip()
    clean_q = re.sub(r'\s+', ' ', clean_q)

    cache = load_serpapi_cache()
    if clean_q in cache:
        cached_urls = cache[clean_q]
        print(f"  ⚡ SerpApi Cache Hit! ({len(cached_urls)} URLs loaded without spending credits)")
        return cached_urls

    params = {
        'engine': 'google',
        'q': clean_q,
        'api_key': api_key,
        'hl': 'vi',
        'gl': 'vn',
        'num': max_results
    }
    url = 'https://serpapi.com/search.json?' + urllib.parse.urlencode(params)
    
    for retry in range(max_retries):
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                organic = data.get('organic_results', [])
                for item in organic:
                    link = item.get('link')
                    if link:
                        domain = urllib.parse.urlparse(link).netloc.lower()
                        if not any(skip in domain for skip in SKIP_DOMAINS):
                            if link not in clean_urls:
                                clean_urls.append(link)

                # Save to disk cache
                cache[clean_q] = clean_urls
                save_serpapi_cache(cache)
                return clean_urls
        except Exception as e:
            if retry < max_retries - 1:
                time.sleep(2.0)
            else:
                print(f"  ⚠️ SerpApi Error (Attempt {retry+1}/{max_retries}): {e}")
    return clean_urls


def search_google_custom_api(query, api_key, cx, max_results=5):
    """Searches Google via official Google Custom Search JSON API."""
    clean_urls = []
    clean_q = re.sub(r'[\"\“\”\:\:]', ' ', str(query)).strip()
    clean_q = re.sub(r'\s+', ' ', clean_q)
    url = f"https://www.googleapis.com/customsearch/v1?q={urllib.parse.quote(clean_q)}&key={api_key}&cx={cx}&num={max_results}&hl=vi&gl=vn"
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            items = data.get('items', [])
            for item in items:
                link = item.get('link')
                if link:
                    domain = urllib.parse.urlparse(link).netloc.lower()
                    if not any(skip in domain for skip in SKIP_DOMAINS):
                        if link not in clean_urls:
                            clean_urls.append(link)
    except Exception as e:
        print(f"  ⚠️ Google Custom Search API Error: {e}")
    return clean_urls


def search_web(query, engine="serpapi", max_results=5, request_delay=1.5, google_api_key="", google_cx="", serpapi_key=""):
    """Router function supporting SerpApi (Google), official Google Custom Search API, 'hybrid', 'bing', and 'duckduckgo' search engines."""
    if serpapi_key:
        results = search_web_serpapi(query, serpapi_key, max_results=max_results)
        if results:
            return results

    if google_api_key and google_cx:
        results = search_google_custom_api(query, google_api_key, google_cx, max_results=max_results)
        if results:
            return results

    if engine == "bing":
        results = search_web_bing(query, max_results=max_results, request_delay=request_delay)
        if not results:
            results = search_web_ddg(query, max_results=max_results, request_delay=request_delay)
        return results
    elif engine == "duckduckgo":
        results = search_web_ddg(query, max_results=max_results, request_delay=request_delay)
        if not results:
            results = search_web_bing(query, max_results=max_results, request_delay=request_delay)
        return results
    else:  # hybrid: try DDG first, fallback to Bing
        results = search_web_ddg(query, max_results=max_results, request_delay=request_delay)
        if not results:
            results = search_web_bing(query, max_results=max_results, request_delay=request_delay)
        return results


def fetch_and_clean_web_article(url, max_chars=8000, request_delay=1.0):
    """Fetches web page HTML and extracts clean text paragraphs."""
    headers = {
        'User-Agent': USER_AGENTS[int(time.time()) % len(USER_AGENTS)]
    }
    req = urllib.request.Request(url, headers=headers)
    try:
        time.sleep(request_delay)  # Sleep delay between article fetches
        with urllib.request.urlopen(req, timeout=12) as resp:
            html = resp.read().decode('utf-8', errors='ignore')

            # Strip script, style, nav, header, footer, comments
            html = re.sub(r'<(script|style|header|footer|nav|noscript|iframe)[^>]*>.*?</\1>', '', html, flags=re.DOTALL | re.IGNORECASE)
            
            # Extract content from paragraph, headings, and list items
            text_blocks = re.findall(r'<(p|h1|h2|h3|h4|li)[^>]*>(.*?)</\1>', html, flags=re.DOTALL | re.IGNORECASE)
            
            paragraphs = []
            for tag, content in text_blocks:
                clean_text = re.sub(r'<[^>]+>', '', content)
                clean_text = re.sub(r'\s+', ' ', clean_text).strip()
                
                # Filter out short boilerplate, cookie notices, login prompts
                if len(clean_text) > 30 and not any(w in clean_text.lower() for w in ['cookie', 'copyright', 'đăng nhập', 'bản quyền', 'chính sách bảo mật', 'quảng cáo', 'bình luận']):
                    paragraphs.append(clean_text)

            full_text = "\n".join(paragraphs).strip()
            if len(full_text) > 200:
                return full_text[:max_chars]
            return None
    except Exception:
        return None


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


def verify_web_article_with_llm(model, tokenizer, node, article_text, parent_node=None):
    """Verifies if the scraped web article matches the target node entity within parent context."""
    node_name = node.get("name", "")
    node_name_vi = node.get("name_vi", "")
    node_desc = node.get("description", "") or node.get("description_vi", "")

    p_name = parent_node.get("name", "") if parent_node else ""
    p_name_vi = parent_node.get("name_vi", "") if parent_node else ""
    parent_ctx = f"Parent Entity/Location: '{p_name}' ({p_name_vi})" if (p_name or p_name_vi) else "Parent Location: Vietnam"

    system_prompt = "You are a strict data verification assistant."
    user_prompt = f"""Target Entity:
Name: {node_name} (Vietnamese: {node_name_vi})
{parent_ctx}
Context: {node_desc[:250]}

Web Article Snippet:
{article_text[:700]}

Task: Determine if this web article contains relevant information about '{node_name}' ({node_name_vi}) in the context of '{p_name if p_name else 'Vietnam'}'.
Answer ONLY 'YES' if it matches, or 'NO' if it is an unrelated article or generic advertisement.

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


def synthesize_tourism_web_prose_with_llm(model, tokenizer, node_name, article_text, max_new_tokens=1280):
    """Filters web content for all tourism aspects (History, Architecture, Activities, Culture, Legends) and synthesizes deep, extensive English narrative prose."""
    system_prompt = (
        "You are an expert Tourism Knowledge Base Curator and Meticulous Translator. "
        "You extract and synthesize rich, comprehensive tourism knowledge strictly based on provided source text without adding any outside facts or hallucinations."
    )

    user_prompt = f"""You are provided with rich web article text about the tourism entity '{node_name}'.

[SOURCE WEB TEXT]
{article_text[:12000]}

[INSTRUCTIONS FOR COMPREHENSIVE & EXTENSIVE TOURISM PROSE SYNTHESIS]
1. WRITE AN IN-DEPTH, EXTENSIVE, HIGHLY DETAILED NARRATIVE PROSE (VĂN XUÔI CHI TIẾT & SÂU SẮC).
2. DO NOT SUMMARIZE BRIEFLY. Preserve all rich descriptive details, historical dates, specific architectural features, traditional craftsmanship methods, cultural background, surrounding environment, and visitor experiences present in the source text.
3. EXPAND IN DETAIL ON ALL TOURISM & CULTURAL ASPECTS:
   - History, Origin, Dates & Legends (Lịch sử, Nguồn gốc, Nhân vật lịch sử & Truyền thuyết).
   - Architecture, Structure, Materials & Visual Elements (Kiến trúc, Chi tiết hoa văn, Bố cục không gian, Vật liệu).
   - Cultural Significance, Traditions & Local Crafts/Cuisine (Văn hóa, Ý nghĩa tâm linh, Quy trình chế biến/làm gốm/đặc sản).
   - Visitor Sights, Atmosphere & Experience (Trải nghiệm tham quan, Khung cảnh xung quanh & Nhịp sống).
4. OMIT UNNECESSARY COMMERCIAL FLUFF:
   - Omit ticket prices, phone numbers, booking links, vehicle directions, ads, and personal travel blogger intros.
5. STRICT FAITHFULNESS: Use ONLY facts present in the provided web text. Do NOT add, infer, or fabricate any outside facts or unmentioned information.
6. FORMAT: Output strictly as multiple long, continuous, fluent ENGLISH NARRATIVE PROSE (văn xuôi) paragraphs. Do NOT use bullet points, list items, or raw code.
7. ENTITY CLARITY: Always use explicit entity name '{node_name}' instead of vague pronouns.
8. LANGUAGE: Output MUST be entirely in ENGLISH.

[DETAILED ENGLISH TOURISM PROSE OUTPUT]:"""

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
            min_new_tokens=60,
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
    parser = argparse.ArgumentParser(description="Search Tourism Websites, Verify with LLM, and Synthesize Tourism English Prose.")
    parser.add_argument("--json_input", type=str, default="kb_full_export_2026-08-23.json", help="Input KB export JSON file")
    parser.add_argument("--llm_model", type=str, default="qwen2.5_14b", choices=list(MODEL_MAP.keys()), help="LLM model key to use")
    parser.add_argument("--custom_model_path", type=str, default="", help="Custom HuggingFace model path override")
    parser.add_argument("--output_dir", type=str, default="extracted_knowledge_web", help="Base output directory for Web knowledge")
    parser.add_argument("--load_in_4bit", action="store_true", help="Load model in 4-bit quantization")
    parser.add_argument("--max_new_tokens", type=int, default=768, help="Max new tokens per node synthesis")
    parser.add_argument("--request_delay", type=float, default=2.0, help="Delay in seconds between web requests to prevent rate-limit blocking")
    parser.add_argument("--search_engine", type=str, default="hybrid", choices=["bing", "duckduckgo", "hybrid"], help="Web search engine to use")
    parser.add_argument("--google_api_key", type=str, default="", help="Optional Google Custom Search API Key")
    parser.add_argument("--google_cx", type=str, default="", help="Optional Google Custom Search Engine CX ID")
    parser.add_argument("--serpapi_key", type=str, default="05697be49c6666b67d24c648df535ba20098665e0ee4115d68998862dde5b5be", help="SerpApi Key for Google Search Engine")
    args = parser.parse_args()

    model_path = args.custom_model_path if args.custom_model_path else MODEL_MAP[args.llm_model]
    model_key = args.llm_model if not args.custom_model_path else sanitize_filename(args.custom_model_path.split('/')[-1])

    model_output_dir = os.path.join(args.output_dir, model_key)
    os.makedirs(model_output_dir, exist_ok=True)

    consolidated_json_path = os.path.join(args.output_dir, f"{model_key}_web_knowledge_all_nodes.json")

    if not os.path.exists(args.json_input):
        print(f"❌ Error: Input JSON file '{args.json_input}' not found!")
        sys.exit(1)

    print(f"📄 Loading KB dataset from '{args.json_input}'...")
    with open(args.json_input, "r", encoding="utf-8") as f:
        kb_data = json.load(f)

    nodes = kb_data.get("nodes_flat", [])
    total_nodes = len(nodes)
    print(f"📊 Found {total_nodes} nodes in total.")

    id_to_node = {n.get("id"): n for n in nodes if n.get("id")}
    model, tokenizer = load_llm_and_tokenizer(model_key, model_path, load_in_4bit=args.load_in_4bit)

    all_nodes_web_knowledge = []
    skipped_count = 0
    success_count = 0
    not_found_count = 0

    if args.serpapi_key:
        engine_str = "SERPAPI (GOOGLE SEARCH)"
    elif args.google_api_key and args.google_cx:
        engine_str = "GOOGLE CUSTOM SEARCH API"
    else:
        engine_str = args.search_engine.upper()

    print(f"\n🌐 Starting Vietnamese Tourism Web search [{engine_str}], verification, and synthesis for {total_nodes} nodes...")
    pbar = tqdm(nodes, desc=f"Web Extract [{model_key}]")
    for idx, node in enumerate(pbar):
        kb_id = node.get("kb_id") or node.get("id") or f"node_{idx}"
        safe_kb_id = sanitize_filename(kb_id)
        txt_filename = f"{safe_kb_id}.txt"
        txt_filepath = os.path.join(model_output_dir, txt_filename)

        node_name = node.get("name", "")
        node_name_vi = node.get("name_vi", "")

        parent_id = node.get("parent_id")
        parent_node = id_to_node.get(parent_id, {}) if parent_id else {}
        parent_name = parent_node.get("name", "")
        parent_name_vi = parent_node.get("name_vi", "")

        parent_info_str = f" [Parent: {parent_name_vi or parent_name}]" if (parent_name or parent_name_vi) else ""
        tqdm.write(f"\n[{idx + 1}/{total_nodes}] 📌 Processing Node: '{node_name}' ({node_name_vi}){parent_info_str} [ID: {kb_id}]")

        # Check if already processed (Resume Logic)
        if os.path.exists(txt_filepath) and os.path.getsize(txt_filepath) > 20:
            with open(txt_filepath, "r", encoding="utf-8") as f_exist:
                web_prose = f_exist.read().strip()
            skipped_count += 1
            source_url = "Resumed from existing file"
            tqdm.write(f"  ⏩ Resumed (Skipped - TXT file already exists: {txt_filepath})")
        else:
            verified_url = None
            verified_article_text = None

            # Clean exhibit prefixes like "Tầng 4:", "Tầng 1:", "Sảnh", "Phòng"
            clean_node_vi = re.sub(r'^(Tầng|Khu|Sảnh|Phòng)\s+\d+[\:\-]?\s*', '', node_name_vi, flags=re.IGNORECASE).strip()
            clean_node_vi = re.sub(r'[\"\“\”\:\:]', ' ', clean_node_vi).strip()
            clean_node_vi = re.sub(r'\s+', ' ', clean_node_vi)

            # Vietnamese Keyword Search Queries Hierarchy
            search_queries = []
            if clean_node_vi and parent_name_vi and clean_node_vi != parent_name_vi:
                search_queries.append(f"{clean_node_vi} {parent_name_vi} du lịch")
            if node_name_vi and parent_name_vi and node_name_vi != clean_node_vi and f"{node_name_vi} {parent_name_vi}" not in search_queries:
                search_queries.append(f"{node_name_vi} {parent_name_vi} du lịch")
            if clean_node_vi:
                search_queries.append(f"{clean_node_vi} Hà Nội du lịch kinh nghiệm")
            if parent_name_vi:
                search_queries.append(f"{parent_name_vi} du lịch trưng bày triển lãm")

            # Quota Saver Optimization: When using SerpApi, restrict to exactly 1 query per node (which returns 8 Google results)
            if args.serpapi_key and search_queries:
                search_queries = [search_queries[0]]

            all_candidate_urls = []
            for q_str in search_queries:
                urls = search_web(
                    q_str, engine=args.search_engine, max_results=5, request_delay=args.request_delay,
                    google_api_key=args.google_api_key, google_cx=args.google_cx, serpapi_key=args.serpapi_key
                )
                for u in urls:
                    if u not in all_candidate_urls:
                        all_candidate_urls.append(u)
                if len(all_candidate_urls) >= 7:
                    break
            
            node_sources_data = []
            min_sources = 2

            if all_candidate_urls:
                tqdm.write(f"  📑 Found {len(all_candidate_urls)} candidate web URL(s). Fetching & Verifying (Target: Min {min_sources} sources)...")
                for url_idx, u in enumerate(all_candidate_urls):
                    tqdm.write(f"    - Fetching Candidate #{url_idx+1}: {u}")
                    article_text = fetch_and_clean_web_article(u, max_chars=7000, request_delay=args.request_delay)
                    if not article_text:
                        tqdm.write(f"      ❌ Web page content too short or failed to fetch. Trying next URL...")
                        continue

                    tqdm.write(f"      🤖 Verifying {len(article_text)} chars with LLM...")
                    if verify_web_article_with_llm(model, tokenizer, node, article_text, parent_node=parent_node):
                        tqdm.write(f"      ✅ LLM Verification: MATCH CONFIRMED!")
                        src_idx = len(node_sources_data) + 1
                        
                        tqdm.write(f"      📝 Synthesizing Independent Tourism Knowledge for Source #{src_idx} [{u}]...")
                        src_prose = synthesize_tourism_web_prose_with_llm(
                            model, tokenizer, node_name, article_text, max_new_tokens=args.max_new_tokens
                        )

                        # Save individual source TXT file
                        src_txt_filename = f"{safe_kb_id}_source{src_idx}.txt"
                        src_txt_filepath = os.path.join(model_output_dir, src_txt_filename)
                        with open(src_txt_filepath, "w", encoding="utf-8") as f_src:
                            f_src.write(f"Source #{src_idx} Web URL: {u}\nNode: {node_name} ({node_name_vi})\nParent Node: {parent_name} ({parent_name_vi})\n\n{src_prose}")

                        node_sources_data.append({
                            "source_index": src_idx,
                            "web_url": u,
                            "txt_file": src_txt_filename,
                            "web_knowledge_en": src_prose
                        })

                        tqdm.write(f"      💾 Saved Source #{src_idx} independent output to '{src_txt_filepath}' ({len(src_prose)} chars)")

                        if len(node_sources_data) >= 2:
                            break
                    else:
                        tqdm.write(f"      ❌ LLM Verification: NOT MATCHED. Trying next URL...")
            else:
                tqdm.write(f"  ⚠️ No web search result URLs found.")

            if node_sources_data:
                # Save consolidated main TXT file combining independent sections
                txt_blocks = []
                for src in node_sources_data:
                    txt_blocks.append(
                        f"================================================================================\n"
                        f"INDEPENDENT WEB SOURCE #{src['source_index']}: {src['web_url']}\n"
                        f"================================================================================\n"
                        f"{src['web_knowledge_en']}"
                    )
                combined_txt_content = f"Node: {node_name} ({node_name_vi})\nParent Node: {parent_name} ({parent_name_vi})\nTotal Independent Sources: {len(node_sources_data)}\n\n" + "\n\n".join(txt_blocks)

                with open(txt_filepath, "w", encoding="utf-8") as f_out:
                    f_out.write(combined_txt_content)

                success_count += 1
                tqdm.write(f"  💾 Saved consolidated TXT ({len(node_sources_data)} independent sources) to '{txt_filepath}'")
            else:
                not_found_count += 1
                tqdm.write(f"  ⚠️ Skipped node: No verified web article found across all URLs.")

            node_record = {
                "index": idx,
                "id": node.get("id"),
                "kb_id": kb_id,
                "name": node.get("name"),
                "name_vi": node.get("name_vi"),
                "parent_id": node.get("parent_id"),
                "parent_name": parent_name,
                "num_web_sources": len(node_sources_data),
                "web_urls": [s["web_url"] for s in node_sources_data],
                "llm_model": model_key,
                "sources": node_sources_data
            }
            all_nodes_web_knowledge.append(node_record)

    # Save consolidated JSON file
    print(f"\n💾 Saving consolidated Web knowledge JSON to '{consolidated_json_path}'...")
    with open(consolidated_json_path, "w", encoding="utf-8") as f_json:
        json.dump({
            "export_info": kb_data.get("export_info", {}),
            "llm_model": model_key,
            "total_nodes": len(all_nodes_web_knowledge),
            "nodes_web_knowledge": all_nodes_web_knowledge
        }, f_json, ensure_ascii=False, indent=2)

    print(f"\n✅ ==================== WEB TOURISM EXTRACTION COMPLETED ====================")
    print(f"✅ LLM Model             : {model_key}")
    print(f"📁 Web TXT Directory     : {model_output_dir}")
    print(f"📄 Consolidated JSON     : {consolidated_json_path}")
    print(f"⏩ Skipped (Resumed)     : {skipped_count} nodes")
    print(f"✨ Successfully Extracted : {success_count} nodes")
    print(f"⚠️ Web Article Not Found  : {not_found_count} nodes")
    print(f"=========================================================================\n")


if __name__ == "__main__":
    main()
