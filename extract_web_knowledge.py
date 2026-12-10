import os
import sys
import json
import re
import html
import base64
import time
import argparse
import urllib.request
import urllib.parse
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable
    tqdm.write = print

from src.utils.kb_llm import (
    MODEL_MAP,
    sanitize_filename,
    load_llm_and_tokenizer,
    generate_chat_response,
)

SKIP_DOMAINS = [
    'bing.com', 'microsoft.com', 'live.com', 'msn.com', 'google.com', 'facebook.com', 'youtube.com', 'wikipedia.org', 'instagram.com', 'tiktok.com',
    'dienmayxanh.com', 'dienmaycholon.com', 'meta.vn', 'shopee.vn', 'lazada.vn', 'tiki.vn', 'cellphones.com.vn', 'fptshop.com.vn', 'panasonic.com',
    'samsung.com', 'canva.com', 'picsart.com', 'autodraw.com', 'draw.chat', 'wigglypaint.com', 'adobe.com', 'github.com', 'zhihu.com', 'mogi.vn',
    'batdongsan.com.vn', 'sachgiai.com', 'tinhte.vn', 'voz.vn', 'ibispaint.com', 'tomau.vn', 'websosanh.vn', 'hc.com.vn', 'bluestone.com.vn',
    'modrinth.com', 'curseforge.com', 'glasgowshops.com', 'streetlist.co.uk', 'wikiwand.com', 'reddit.com', 'office.com', 'axisbank.com',
    'pinterest.com', 'meta.com', 'accor.com', 'stackexchange.com', 'disaportal.gsi.go.jp', '52pojie.cn', 'chatgpt.com', 'openai.com', 'ups.com',
]

USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36',
]

BOILERPLATE_KEYWORDS = (
    'cookie', 'copyright', 'đăng nhập', 'bản quyền',
    'chính sách bảo mật', 'quảng cáo', 'bình luận',
)

SERPAPI_CACHE_FILE = "serpapi_cache.json"


def _is_valid_target_url(u):
    if not u or not u.startswith('http'):
        return False
    domain = urllib.parse.urlparse(u).netloc.lower()
    if not domain:
        return False
    if any(skip in domain for skip in SKIP_DOMAINS):
        return False
    return True


def decode_bing_u_param(b64_token):
    """Decodes Bing `u=a1...` Base64-encoded redirect URLs safely."""
    b64_fixed = b64_token.replace('-', '+').replace('_', '/')
    b64_pad = b64_fixed + '=' * (-len(b64_fixed) % 4)
    return base64.b64decode(b64_pad).decode('utf-8', errors='ignore')


def search_web_bing(query, max_results=5, max_retries=2, request_delay=1.5):
    """Searches web using Bing Desktop HTML search interface with Base64 & Cite link decoding."""
    clean_urls = []
    clean_q = re.sub(r'[\"\“\”\:\:]', ' ', str(query)).strip()
    clean_q = re.sub(r'\s+', ' ', clean_q)

    for retry in range(max_retries):
        headers = {
            'User-Agent': USER_AGENTS[(retry + int(time.time())) % len(USER_AGENTS)],
            'Accept-Language': 'vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7',
            'Cookie': 'SRCHHPGUSR=SRCHLANG=vi; _EDGE_S=mkt=vi-vn',
        }
        url = f'https://www.bing.com/search?q={urllib.parse.quote(clean_q)}&setlang=vi'
        try:
            time.sleep(request_delay)
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw_html = resp.read().decode('utf-8', errors='ignore')

                algo_blocks = re.findall(r'<li class="b_algo"[^>]*>(.*?)</li>', raw_html, flags=re.DOTALL)
                target_blocks = algo_blocks if algo_blocks else [raw_html]

                for block in target_blocks:
                    # 1. Base64 u=a1... decoding
                    u_params = re.findall(r'(?:&amp;|&)u=a1([a-zA-Z0-9_\-\+\/]+)', block)
                    for b64 in u_params:
                        try:
                            u = decode_bing_u_param(b64)
                            if _is_valid_target_url(u) and u not in clean_urls:
                                clean_urls.append(u)
                        except Exception:
                            pass

                    # 2. Cite tag extraction fallback
                    cites = re.findall(r'<cite[^>]*>(.*?)</cite>', block, flags=re.DOTALL)
                    for c in cites:
                        c_clean = html.unescape(re.sub(r'<[^>]+>', '', c))
                        c_clean = re.sub(r'\s*›\s*', '/', c_clean).strip()
                        c_clean = re.sub(r'\s+.*', '', c_clean)
                        if c_clean and not c_clean.startswith('http'):
                            c_clean = 'https://' + c_clean
                        if _is_valid_target_url(c_clean) and c_clean not in clean_urls:
                            clean_urls.append(c_clean)

                    if len(clean_urls) >= max_results:
                        break

            if clean_urls:
                return clean_urls[:max_results]
        except Exception:
            time.sleep(request_delay * 1.5)

    return clean_urls[:max_results]


def search_web_ddg(query, max_results=5, max_retries=2, request_delay=1.5):
    """DuckDuckGo HTML search with User-Agent rotation."""
    clean_urls = []
    clean_q = re.sub(r'[\"\“\”\:\:]', ' ', str(query)).strip()
    clean_q = re.sub(r'\s+', ' ', clean_q)

    for retry in range(max_retries):
        headers = {
            'User-Agent': USER_AGENTS[(retry + int(time.time())) % len(USER_AGENTS)],
            'Content-Type': 'application/x-www-form-urlencoded',
        }
        search_url = 'https://html.duckduckgo.com/html/'
        data = urllib.parse.urlencode({'q': clean_q}).encode('utf-8')
        try:
            time.sleep(request_delay)
            req = urllib.request.Request(search_url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw_html = resp.read().decode('utf-8', errors='ignore')
                raw_links = re.findall(r'class="result__url" href="([^"]+)"', raw_html)
                for link in raw_links:
                    m = re.search(r'uddg=([^&]+)', link)
                    target_url = urllib.parse.unquote(m.group(1)) if m else html.unescape(link)
                    if _is_valid_target_url(target_url) and target_url not in clean_urls:
                        clean_urls.append(target_url)
                    if len(clean_urls) >= max_results:
                        break
            if clean_urls:
                return clean_urls[:max_results]
        except Exception:
            time.sleep(request_delay * 1.5)

    return clean_urls[:max_results]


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
    """Searches Google via SerpApi JSON service with persistent disk caching."""
    clean_urls = []
    clean_q = re.sub(r'[\"\“\”\:\:]', ' ', str(query)).strip()
    clean_q = re.sub(r'\s+', ' ', clean_q)

    cache = load_serpapi_cache()
    if clean_q in cache:
        cached_urls = cache[clean_q]
        print(f"  ⚡ SerpApi Cache Hit! ({len(cached_urls)} URLs loaded without spending credits)")
        return cached_urls[:max_results]

    params = {
        'engine': 'google',
        'q': clean_q,
        'api_key': api_key,
        'hl': 'vi',
        'gl': 'vn',
        'num': max_results,
    }
    url = 'https://serpapi.com/search.json?' + urllib.parse.urlencode(params)

    for retry in range(max_retries):
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                for item in data.get('organic_results', []):
                    link = item.get('link')
                    if _is_valid_target_url(link) and link not in clean_urls:
                        clean_urls.append(link)

                cache[clean_q] = clean_urls
                save_serpapi_cache(cache)
                return clean_urls[:max_results]
        except Exception as e:
            if retry < max_retries - 1:
                time.sleep(2.0)
            else:
                print(f"  ⚠️ SerpApi Error (Attempt {retry + 1}/{max_retries}): {e}")
    return clean_urls[:max_results]


def search_google_custom_api(query, api_key, cx, max_results=5):
    """Searches Google via official Google Custom Search JSON API."""
    clean_urls = []
    clean_q = re.sub(r'[\"\“\”\:\:]', ' ', str(query)).strip()
    clean_q = re.sub(r'\s+', ' ', clean_q)
    url = (
        f"https://www.googleapis.com/customsearch/v1"
        f"?q={urllib.parse.quote(clean_q)}&key={api_key}&cx={cx}&num={max_results}&hl=vi&gl=vn"
    )
    try:
        with urllib.request.urlopen(urllib.request.Request(url), timeout=10) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            for item in data.get('items', []):
                link = item.get('link')
                if _is_valid_target_url(link) and link not in clean_urls:
                    clean_urls.append(link)
    except Exception as e:
        print(f"  ⚠️ Google Custom Search API Error: {e}")
    return clean_urls[:max_results]


def search_web(query, engine="hybrid", max_results=5, request_delay=1.5, google_api_key="", google_cx="", serpapi_key=""):
    """Router supporting SerpApi, Google Custom Search API, Bing, DuckDuckGo, and hybrid fallback."""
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
        return results if results else search_web_ddg(query, max_results=max_results, request_delay=request_delay)
    if engine == "duckduckgo":
        results = search_web_ddg(query, max_results=max_results, request_delay=request_delay)
        return results if results else search_web_bing(query, max_results=max_results, request_delay=request_delay)

    results = search_web_ddg(query, max_results=max_results, request_delay=request_delay)
    return results if results else search_web_bing(query, max_results=max_results, request_delay=request_delay)


def extract_clean_text_from_html(raw_html, max_chars=8000):
    """
    Extracts clean, HTML-unescaped article paragraphs using BeautifulSoup when installed,
    with a robust HTML-unescaped regex fallback.
    """
    paragraphs = []
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style", "header", "footer", "nav", "noscript", "iframe", "aside", "form"]):
            tag.decompose()
        for el in soup.find_all(["p", "h1", "h2", "h3", "h4", "li"]):
            clean_text = re.sub(r'\s+', ' ', el.get_text(" ", strip=True)).strip()
            if len(clean_text) > 30 and not any(w in clean_text.lower() for w in BOILERPLATE_KEYWORDS):
                paragraphs.append(clean_text)
    except Exception:
        cleaned = re.sub(
            r'<(script|style|header|footer|nav|noscript|iframe)[^>]*>.*?</\1>',
            '',
            raw_html,
            flags=re.DOTALL | re.IGNORECASE,
        )
        text_blocks = re.findall(r'<(p|h1|h2|h3|h4|li)[^>]*>(.*?)</\1>', cleaned, flags=re.DOTALL | re.IGNORECASE)
        for _, content in text_blocks:
            clean_text = html.unescape(re.sub(r'<[^>]+>', ' ', content))
            clean_text = re.sub(r'\s+', ' ', clean_text).strip()
            if len(clean_text) > 30 and not any(w in clean_text.lower() for w in BOILERPLATE_KEYWORDS):
                paragraphs.append(clean_text)

    # Deduplicate adjacent/repeated boilerplate lines
    dedup = list(dict.fromkeys(paragraphs))
    full_text = "\n".join(dedup).strip()
    if len(full_text) > 200:
        return full_text[:max_chars]
    return None


def fetch_and_clean_web_article(url, max_chars=8000, request_delay=1.0):
    """Fetches web page HTML and extracts clean text paragraphs."""
    headers = {'User-Agent': USER_AGENTS[int(time.time()) % len(USER_AGENTS)]}
    req = urllib.request.Request(url, headers=headers)
    try:
        time.sleep(request_delay)
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw_html = resp.read().decode('utf-8', errors='ignore')
        return extract_clean_text_from_html(raw_html, max_chars=max_chars)
    except Exception:
        return None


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

    response = generate_chat_response(model, tokenizer, system_prompt, user_prompt, max_new_tokens=10).upper()
    return response.startswith("YES") or ("YES" in response and "NO" not in response)


def synthesize_tourism_web_prose_with_llm(model, tokenizer, node_name, article_text, max_new_tokens=1024):
    """Synthesizes deep, extensive English narrative prose strictly grounded in the scraped web article."""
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

    return generate_chat_response(
        model,
        tokenizer,
        system_prompt,
        user_prompt,
        max_new_tokens=max_new_tokens,
        min_new_tokens=60,
    )


def _find_root_location_vi(node, id_to_node):
    """Walks up parent_id pointers to identify the regional/city anchor dynamically (no hardcoded city)."""
    curr = node
    visited = set()
    while curr and curr.get("parent_id") and curr.get("parent_id") not in visited:
        pid = curr["parent_id"]
        visited.add(pid)
        parent = id_to_node.get(pid)
        if not parent:
            break
        curr = parent
    if curr and curr is not node:
        return curr.get("name_vi") or curr.get("name") or "Việt Nam"
    return "Việt Nam"


def load_resumed_web_sources(txt_filepath, meta_filepath):
    """Restores structured sources metadata cleanly when resuming previously processed nodes."""
    if os.path.exists(meta_filepath):
        try:
            with open(meta_filepath, "r", encoding="utf-8") as f_meta:
                data = json.load(f_meta)
                if isinstance(data, list):
                    return data
        except Exception:
            pass

    # Fallback: parse sections directly from the consolidated TXT file
    sources = []
    if os.path.exists(txt_filepath):
        with open(txt_filepath, "r", encoding="utf-8") as f_txt:
            content = f_txt.read()
        pattern = re.compile(
            r"={10,}\s*\nINDEPENDENT WEB SOURCE #(\d+):\s*(.*?)\s*\n={10,}\s*\n(.*?)(?=\n={10,}\s*\nINDEPENDENT WEB SOURCE #|\Z)",
            flags=re.DOTALL,
        )
        for m in pattern.finditer(content):
            sources.append({
                "source_index": int(m.group(1)),
                "web_url": m.group(2).strip(),
                "txt_file": os.path.basename(txt_filepath),
                "web_knowledge_en": m.group(3).strip(),
            })
        if not sources and content.strip():
            sources.append({
                "source_index": 1,
                "web_url": "Resumed from existing file",
                "txt_file": os.path.basename(txt_filepath),
                "web_knowledge_en": content.strip(),
            })
    return sources


def main():
    parser = argparse.ArgumentParser(description="Search Tourism Websites, Verify with LLM, and Synthesize Tourism English Prose.")
    parser.add_argument("--json_input", type=str, default="kb_full_export_2026-08-23.json", help="Input KB export JSON file")
    parser.add_argument("--llm_model", type=str, default="qwen2.5_14b", choices=list(MODEL_MAP.keys()), help="LLM model key to use")
    parser.add_argument("--custom_model_path", type=str, default="", help="Custom HuggingFace model path override")
    parser.add_argument("--output_dir", type=str, default="extracted_knowledge_web", help="Base output directory for Web knowledge")
    parser.add_argument("--load_in_4bit", action="store_true", help="Load model in 4-bit quantization")
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="Max new tokens per node synthesis")
    parser.add_argument("--request_delay", type=float, default=2.0, help="Delay in seconds between web requests")
    parser.add_argument("--search_engine", type=str, default="hybrid", choices=["bing", "duckduckgo", "hybrid"], help="Fallback web search engine")
    parser.add_argument("--google_api_key", type=str, default=os.environ.get("GOOGLE_API_KEY", ""), help="Google Custom Search API Key (or env GOOGLE_API_KEY)")
    parser.add_argument("--google_cx", type=str, default=os.environ.get("GOOGLE_CX", ""), help="Google Custom Search Engine CX ID (or env GOOGLE_CX)")
    parser.add_argument("--serpapi_key", type=str, default=os.environ.get("SERPAPI_KEY", ""), help="SerpApi Key (or env SERPAPI_KEY; never hardcode in source)")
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

    print(f"\n🌐 Starting Tourism Web search [{engine_str}], verification, and synthesis for {total_nodes} nodes...")
    pbar = tqdm(nodes, desc=f"Web Extract [{model_key}]")
    for idx, node in enumerate(pbar):
        kb_id = node.get("kb_id") or node.get("id") or f"node_{idx}"
        safe_kb_id = sanitize_filename(kb_id)
        txt_filepath = os.path.join(model_output_dir, f"{safe_kb_id}.txt")
        meta_filepath = os.path.join(model_output_dir, f"{safe_kb_id}.meta.json")

        node_name = node.get("name", "")
        node_name_vi = node.get("name_vi", "")

        parent_id = node.get("parent_id")
        parent_node = id_to_node.get(parent_id, {}) if parent_id else {}
        parent_name = parent_node.get("name", "")
        parent_name_vi = parent_node.get("name_vi", "")
        root_location_vi = _find_root_location_vi(node, id_to_node)

        parent_info_str = f" [Parent: {parent_name_vi or parent_name}]" if (parent_name or parent_name_vi) else ""
        tqdm.write(f"\n[{idx + 1}/{total_nodes}] 📌 Processing Node: '{node_name}' ({node_name_vi}){parent_info_str} [ID: {kb_id}]")

        if os.path.exists(txt_filepath) and os.path.getsize(txt_filepath) > 20:
            node_sources_data = load_resumed_web_sources(txt_filepath, meta_filepath)
            skipped_count += 1
            tqdm.write(f"  ⏩ Resumed ({len(node_sources_data)} source(s) restored from '{txt_filepath}')")
        else:
            clean_node_vi = re.sub(r'^(Tầng|Khu|Sảnh|Phòng)\s+\d+[\:\-]?\s*', '', node_name_vi, flags=re.IGNORECASE).strip()
            clean_node_vi = re.sub(r'[\"\“\”\:\:]', ' ', clean_node_vi).strip()
            clean_node_vi = re.sub(r'\s+', ' ', clean_node_vi)

            search_queries = []
            if clean_node_vi and parent_name_vi and clean_node_vi != parent_name_vi:
                search_queries.append(f"{clean_node_vi} {parent_name_vi} du lịch")
            if node_name_vi and parent_name_vi and node_name_vi != clean_node_vi:
                q_alt = f"{node_name_vi} {parent_name_vi} du lịch"
                if q_alt not in search_queries:
                    search_queries.append(q_alt)
            if clean_node_vi:
                search_queries.append(f"{clean_node_vi} {root_location_vi} du lịch kinh nghiệm")
            if parent_name_vi:
                search_queries.append(f"{parent_name_vi} du lịch trưng bày triển lãm")

            # Quota Saver: 1 SerpApi query returning 8 Google results
            if args.serpapi_key and search_queries:
                search_queries = [search_queries[0]]

            per_query_results = 8 if args.serpapi_key else 5
            all_candidate_urls = []
            for q_str in search_queries:
                urls = search_web(
                    q_str,
                    engine=args.search_engine,
                    max_results=per_query_results,
                    request_delay=args.request_delay,
                    google_api_key=args.google_api_key,
                    google_cx=args.google_cx,
                    serpapi_key=args.serpapi_key,
                )
                for u in urls:
                    if u not in all_candidate_urls:
                        all_candidate_urls.append(u)
                if len(all_candidate_urls) >= 8:
                    break

            node_sources_data = []
            min_sources = 2

            if all_candidate_urls:
                tqdm.write(f"  📑 Found {len(all_candidate_urls)} candidate URL(s). Fetching & Verifying (Target: {min_sources} sources)...")
                for url_idx, u in enumerate(all_candidate_urls):
                    tqdm.write(f"    - Fetching Candidate #{url_idx + 1}: {u}")
                    article_text = fetch_and_clean_web_article(u, max_chars=7000, request_delay=args.request_delay)
                    if not article_text:
                        tqdm.write("      ❌ Web page content too short or failed to fetch. Trying next URL...")
                        continue

                    tqdm.write(f"      🤖 Verifying {len(article_text)} chars with LLM...")
                    if verify_web_article_with_llm(model, tokenizer, node, article_text, parent_node=parent_node):
                        tqdm.write("      ✅ LLM Verification: MATCH CONFIRMED!")
                        src_idx = len(node_sources_data) + 1

                        tqdm.write(f"      📝 Synthesizing Independent Tourism Knowledge for Source #{src_idx}...")
                        src_prose = synthesize_tourism_web_prose_with_llm(
                            model,
                            tokenizer,
                            node_name,
                            article_text,
                            max_new_tokens=args.max_new_tokens,
                        )

                        src_txt_filename = f"{safe_kb_id}_source{src_idx}.txt"
                        src_txt_filepath = os.path.join(model_output_dir, src_txt_filename)
                        with open(src_txt_filepath, "w", encoding="utf-8") as f_src:
                            f_src.write(
                                f"Source #{src_idx} Web URL: {u}\n"
                                f"Node: {node_name} ({node_name_vi})\n"
                                f"Parent Node: {parent_name} ({parent_name_vi})\n\n{src_prose}"
                            )

                        node_sources_data.append({
                            "source_index": src_idx,
                            "web_url": u,
                            "txt_file": src_txt_filename,
                            "web_knowledge_en": src_prose,
                        })
                        tqdm.write(f"      💾 Saved Source #{src_idx} to '{src_txt_filepath}' ({len(src_prose)} chars)")

                        if len(node_sources_data) >= min_sources:
                            break
                    else:
                        tqdm.write("      ❌ LLM Verification: NOT MATCHED. Trying next URL...")
            else:
                tqdm.write("  ⚠️ No web search result URLs found.")

            if node_sources_data:
                txt_blocks = []
                for src in node_sources_data:
                    txt_blocks.append(
                        f"================================================================================\n"
                        f"INDEPENDENT WEB SOURCE #{src['source_index']}: {src['web_url']}\n"
                        f"================================================================================\n"
                        f"{src['web_knowledge_en']}"
                    )
                combined_txt_content = (
                    f"Node: {node_name} ({node_name_vi})\n"
                    f"Parent Node: {parent_name} ({parent_name_vi})\n"
                    f"Total Independent Sources: {len(node_sources_data)}\n\n"
                    + "\n\n".join(txt_blocks)
                )
                with open(txt_filepath, "w", encoding="utf-8") as f_out:
                    f_out.write(combined_txt_content)
                with open(meta_filepath, "w", encoding="utf-8") as f_meta:
                    json.dump(node_sources_data, f_meta, ensure_ascii=False, indent=2)

                success_count += 1
                tqdm.write(f"  💾 Saved consolidated TXT ({len(node_sources_data)} sources) to '{txt_filepath}'")
            else:
                not_found_count += 1
                tqdm.write("  ⚠️ Skipped node: No verified web article found across all URLs.")

        # Always append node record (for BOTH resumed and newly extracted nodes!)
        all_nodes_web_knowledge.append({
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
            "sources": node_sources_data,
        })

    print(f"\n💾 Saving consolidated Web knowledge JSON to '{consolidated_json_path}'...")
    with open(consolidated_json_path, "w", encoding="utf-8") as f_json:
        json.dump({
            "export_info": kb_data.get("export_info", {}),
            "llm_model": model_key,
            "total_nodes": len(all_nodes_web_knowledge),
            "nodes_web_knowledge": all_nodes_web_knowledge,
        }, f_json, ensure_ascii=False, indent=2)

    print("\n✅ ==================== WEB TOURISM EXTRACTION COMPLETED ====================")
    print(f"✅ LLM Model             : {model_key}")
    print(f"📁 Web TXT Directory     : {model_output_dir}")
    print(f"📄 Consolidated JSON     : {consolidated_json_path}")
    print(f"⏩ Skipped (Resumed)     : {skipped_count} nodes")
    print(f"✨ Successfully Extracted : {success_count} nodes")
    print(f"⚠️ Web Article Not Found  : {not_found_count} nodes")
    print("=========================================================================\n")


if __name__ == "__main__":
    main()
