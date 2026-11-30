"""Prepare raw detail-page HTML and extract article fields via LLM."""
import html as html_lib
import re
from datetime import datetime
from urllib.parse import urljoin, urlparse

import logging

from config import DOUBAO_CONFIG, RUNTIME_CONFIG
from utils.model_api import chat, estimate_cost
from utils.parse import parse_json
from utils.prompt_templates import html_extract_prompt

logger = logging.getLogger('manual_submit')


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


def _meta_content(raw_html, *names):
    """Extract content/value from <meta> by name or property."""
    for name in names:
        patterns = [
            rf'(?is)<meta[^>]+(?:name|property)=["\']{re.escape(name)}["\'][^>]+content=["\']([^"\']+)["\']',
            rf'(?is)<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:name|property)=["\']{re.escape(name)}["\']',
        ]
        for pat in patterns:
            m = re.search(pat, raw_html or '')
            if m and m.group(1).strip():
                return html_lib.unescape(m.group(1).strip())
    return ''


def _first_img_src(raw_html):
    for m in re.finditer(r'(?is)<img\b[^>]*\bsrc=["\']([^"\']+)["\']', raw_html or ''):
        src = html_lib.unescape(m.group(1).strip())
        if not src or src.startswith('data:'):
            continue
        lower = src.lower()
        if any(x in lower for x in ('logo', 'icon', 'sprite', 'avatar', '1x1', 'pixel')):
            continue
        return src
    return ''


def strip_html_to_text(raw_html, max_chars=None):
    """规则预处理：去掉脚本/样式/布局标签后，再去除全部 HTML 标签，得到纯文本。"""
    max_chars = max_chars or RUNTIME_CONFIG.get('HTML_EXTRACT_MAX_CHARS', 120000)
    text = raw_html or ''

    # 1) 去掉不可见/噪声块
    drop_blocks = (
        'script', 'style', 'noscript', 'svg', 'iframe', 'canvas', 'template',
        'head', 'nav', 'footer', 'aside', 'form', 'button',
    )
    for tag in drop_blocks:
        text = re.sub(rf'(?is)<{tag}\b[^>]*>.*?</{tag}>', ' ', text)
    text = re.sub(r'(?is)<!--.*?-->', ' ', text)

    # 2) 块级标签换成换行，便于保留段落结构
    text = re.sub(
        r'(?is)</?(?:p|div|br|hr|li|tr|h[1-6]|section|article|main|blockquote)[^>]*>',
        '\n',
        text,
    )

    # 3) 去掉剩余全部 HTML 标签
    text = re.sub(r'(?is)<[^>]+>', ' ', text)

    # 4) 实体解码 + 空白规整
    text = html_lib.unescape(text)
    text = text.replace('\xa0', ' ')
    text = re.sub(r'[ \t\f\v]+', ' ', text)
    text = re.sub(r' *\n *', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = text.strip()

    if len(text) > max_chars:
        text = text[:max_chars] + '\n[truncated]'
    return text


def shrink_html(raw_html, max_chars=None):
    """兼容旧名：现为去标签后的纯文本。"""
    return strip_html_to_text(raw_html, max_chars=max_chars)


def prepare_extract_input(raw_html, page_url, page_title=None, max_chars=None):
    """抽取前规则处理：收集 meta/图片提示 + 去标签正文。"""
    og_title = _meta_content(raw_html, 'og:title', 'twitter:title')
    og_image = _meta_content(raw_html, 'og:image', 'twitter:image', 'twitter:image:src')
    publish = _meta_content(
        raw_html,
        'article:published_time',
        'og:published_time',
        'publish_date',
        'pubdate',
        'date',
    )
    img = og_image or _first_img_src(raw_html)
    if img:
        img = urljoin(page_url or '', img)

    plain = strip_html_to_text(raw_html, max_chars=max_chars)
    hint = page_title.strip() if isinstance(page_title, str) and page_title.strip() else ''
    meta_lines = [
        f'页面 URL: {page_url}',
        f'浏览器标题提示: {hint or "(无)"}',
        f'og:title: {og_title or "(无)"}',
        f'疑似发布日期: {publish or "(无)"}',
        f'疑似主图 URL: {img or "(无)"}',
        '',
        '页面纯文本（已去除 HTML 标签）:',
        plain,
    ]
    return {
        'user_payload': '\n'.join(meta_lines),
        'plain_len': len(plain),
        'og_title': og_title,
        'og_image': img,
        'meta_publish': publish,
        'page_title_hint': hint,
    }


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
    """先规则去 HTML 标签，再让模型从纯文本中抽取字段。"""
    settings = settings or DOUBAO_CONFIG
    raw_len = len(raw_html or '')
    logger.info('HTML 预处理开始: raw_html_len=%s url=%s', raw_len, (page_url or '')[:120])
    prepared = prepare_extract_input(raw_html, page_url, page_title=page_title)
    logger.info(
        'HTML 预处理完成: plain_len=%s og_title=%s meta_publish=%s og_image=%s',
        prepared['plain_len'],
        (prepared.get('og_title') or '')[:80] or '(无)',
        prepared.get('meta_publish') or '(无)',
        (prepared.get('og_image') or '')[:120] or '(无)',
    )
    model_name = settings.get('MODEL_NAME') or ''
    logger.info('开始调用大模型抽取正文: model=%s payload_len=%s', model_name, len(prepared['user_payload']))
    text, usage = chat(
        html_extract_prompt + prepared['user_payload'],
        '你是新闻网页结构化抽取专家',
        settings,
    )
    cost = estimate_cost(settings['MODEL_NAME'], usage)
    logger.info(
        '大模型抽取返回: raw_reply_len=%s usage=%s cost=%s',
        len(text or ''), usage, round(cost, 8),
    )
    parsed = validate_html_extract(text)
    if not parsed['pic_set'] and prepared.get('og_image'):
        parsed['pic_set'] = prepared['og_image']
    if parsed['pic_set']:
        parsed['pic_set'] = urljoin(page_url, parsed['pic_set'])
    if not parsed['publish_date'] and prepared.get('meta_publish'):
        parsed['publish_date'] = _parse_date(prepared['meta_publish'])
    hint = prepared.get('page_title_hint') or ''
    if hint and (not parsed['title'] or len(parsed['title']) < 4):
        parsed['title'] = hint[:255]
    elif prepared.get('og_title') and (not parsed['title'] or len(parsed['title']) < 4):
        parsed['title'] = prepared['og_title'][:255]
    parsed['method'] = 'llm'
    parsed['cost'] = round(cost, 8)
    parsed['usage'] = usage
    parsed['plain_len'] = prepared['plain_len']
    logger.info(
        '字段校验完成: title=%s content_len=%s pic_set=%s publish_date=%s',
        (parsed.get('title') or '')[:80],
        len(parsed.get('content') or ''),
        (parsed.get('pic_set') or '')[:120] or '(空)',
        parsed.get('publish_date') or '(空)',
    )
    return parsed
