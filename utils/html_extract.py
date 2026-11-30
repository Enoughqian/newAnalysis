"""Prepare raw detail-page HTML and extract article fields via LLM."""
import re
from datetime import datetime
from urllib.parse import urljoin, urlparse

from config import DOUBAO_CONFIG, RUNTIME_CONFIG
from utils.model_api import chat, estimate_cost
from utils.parse import parse_json
from utils.prompt_templates import html_extract_prompt


def _host(url_or_domain):
    raw = (url_or_domain or '').strip()
    if not raw:
        return ''
    if '://' not in raw:
        raw = 'https://' + raw
    host = urlparse(raw).netloc.lower()
    return host[4:] if host.startswith('www.') else host


def match_platform(url, platforms):
    """platforms: iterable of dicts with platform_id/web_name/domain."""
    host = _host(url)
    if not host:
        return None
    best = None
    best_len = -1
    for row in platforms:
        domain_host = _host(row.get('domain') or '')
        if not domain_host:
            continue
        if host == domain_host or host.endswith('.' + domain_host):
            if len(domain_host) > best_len:
                best = row
                best_len = len(domain_host)
    return best


def shrink_html(raw_html, max_chars=None):
    """Strip scripts/styles/comments only to save tokens; content selection is LLM's job."""
    max_chars = max_chars or RUNTIME_CONFIG.get('HTML_EXTRACT_MAX_CHARS', 120000)
    text = raw_html or ''
    text = re.sub(r'(?is)<script\b[^>]*>.*?</script>', ' ', text)
    text = re.sub(r'(?is)<style\b[^>]*>.*?</style>', ' ', text)
    text = re.sub(r'(?is)<noscript\b[^>]*>.*?</noscript>', ' ', text)
    text = re.sub(r'(?is)<svg\b[^>]*>.*?</svg>', ' ', text)
    text = re.sub(r'(?is)<iframe\b[^>]*>.*?</iframe>', ' ', text)
    text = re.sub(r'(?is)<!--.*?-->', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    if len(text) > max_chars:
        text = text[:max_chars] + '\n<!-- truncated for model input -->'
    return text


def _parse_date(value):
    if not value:
        return None
    text = str(value).strip()
    for fmt in ('%Y-%m-%dT%H:%M:%S%z', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S',
                '%Y-%m-%d', '%d-%b-%Y', '%B %d, %Y'):
        try:
            cleaned = text.replace('Z', '+0000')
            if fmt.endswith('%z') and re.search(r'[+-]\d{2}:\d{2}$', cleaned):
                cleaned = cleaned[:-3] + cleaned[-2:]
            return datetime.strptime(cleaned[:26], fmt).replace(tzinfo=None)
        except ValueError:
            continue
    match = re.search(r'(\d{4}-\d{2}-\d{2})', text)
    if match:
        return datetime.strptime(match.group(1), '%Y-%m-%d')
    return None


def validate_html_extract(text):
    ok, result = parse_json(text)
    if not ok or not isinstance(result, dict):
        raise ValueError('HTML 抽取结果不是合法 JSON 对象')
    title = result.get('title')
    content = result.get('content')
    if not isinstance(title, str) or not title.strip():
        raise ValueError('HTML 抽取缺少 title')
    if not isinstance(content, str) or len(content.strip()) < 40:
        raise ValueError('HTML 抽取正文过短或缺失')
    pic = result.get('pic_set') or result.get('image') or ''
    if pic is None:
        pic = ''
    if not isinstance(pic, str):
        raise ValueError('pic_set 必须是字符串')
    publish = result.get('publish_date')
    if publish is not None and not isinstance(publish, str):
        raise ValueError('publish_date 必须是字符串或 null')
    return {
        'title': title.strip()[:255],
        'content': content.strip(),
        'pic_set': pic.strip(),
        'publish_date': _parse_date(publish) if publish else None,
    }


def extract_article_with_llm(raw_html, page_url, page_title=None, settings=None):
    """Use the summary model to turn raw H5 into plain-text article fields."""
    settings = settings or DOUBAO_CONFIG
    cleaned = shrink_html(raw_html)
    hint = page_title.strip() if isinstance(page_title, str) and page_title.strip() else ''
    user = (
        f'页面 URL: {page_url}\n'
        f'浏览器标题提示: {hint or "(无)"}\n\n'
        f'原始 HTML（已去除 script/style）:\n{cleaned}'
    )
    text, usage = chat(html_extract_prompt + user, '你是新闻网页结构化抽取专家', settings)
    cost = estimate_cost(settings['MODEL_NAME'], usage)
    parsed = validate_html_extract(text)
    if parsed['pic_set']:
        parsed['pic_set'] = urljoin(page_url, parsed['pic_set'])
    if hint and (not parsed['title'] or len(parsed['title']) < 4):
        parsed['title'] = hint[:255]
    parsed['method'] = 'llm'
    parsed['cost'] = round(cost, 8)
    parsed['usage'] = usage
    return parsed
