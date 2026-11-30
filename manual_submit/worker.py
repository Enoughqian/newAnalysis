#!/usr/bin/env python3
"""Poll news_manual_origin every few seconds and promote plugin submissions to formal_news."""
import logging
import os
import sys
import time
from datetime import datetime
from urllib.parse import urlparse

# Allow `python manual_submit/worker.py` from repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DOUBAO_CONFIG, LLM_CONFIG
from utils.html_extract import extract_article_with_llm, match_platform
from utils.manual_db import (
    INGEST_PLUGIN,
    STATUS_DONE,
    STATUS_FAILED,
    allocate_news_id,
    claim_next_pending,
    ensure_schema,
    list_platforms,
    mark_manual,
    update_list_task_meta,
    upsert_formal_news,
    upsert_news_detail,
)
from utils.model_api import chat, estimate_cost, validate_model_config
from utils.parse import count_words, calculate_abstract_length, validate_classification, validate_summary
from utils.prompt_templates import (
    base_content_prompt,
    classify_prompt,
    country_normalization_map,
    short_content_prompt,
)

logger = logging.getLogger('manual_submit')


def _join_list(values, sep=';'):
    return sep.join(v for v in values if v)


def _normalize_countries(countries):
    result = []
    for country in countries or []:
        country = country.strip().split('(')[0].split('（')[0]
        country = country_normalization_map.get(country, country)
        if country and country not in result:
            result.append(country)
    return result


def _domain_from_url(url):
    parsed = urlparse(url)
    host = (parsed.netloc or '').lower()
    if host.startswith('www.'):
        host = host[4:]
    return host or (url[:255] if url else '')


def classify_title(title):
    import json
    text, usage = chat(
        classify_prompt + json.dumps([title], ensure_ascii=False),
        '你是新闻分类与判断专家',
        LLM_CONFIG,
    )
    cost = estimate_cost(LLM_CONFIG['MODEL_NAME'], usage)
    result = validate_classification(text, 1)['1']
    theme = result['theme'] if result.get('flag') else ''
    return theme, cost


def summarize_content(content):
    length = count_words(content)
    if length < 250:
        prompt = short_content_prompt
    else:
        minimum = calculate_abstract_length(length)
        maximum = min(minimum * 2, 300)
        prompt = base_content_prompt.format(min_abstract_len=minimum, max_abstract_len=maximum)
    text, usage = chat(prompt + content, '你是新闻阅读与结构化整理专家', DOUBAO_CONFIG)
    cost = estimate_cost(DOUBAO_CONFIG['MODEL_NAME'], usage)
    answer = validate_summary(text)
    countries = _normalize_countries(answer.get('country') or [])
    abstract = answer['title'].strip() + '\n' + answer['abstract'].strip()
    return {
        'title_translate': answer['title'].strip()[:255],
        'abstract': abstract,
        'keywords': answer.get('keywords') or [],
        'countries': countries,
        'cost': cost,
    }


def process_row(row, platforms):
    manual_id = row['id']
    url = row['url']
    total_cost = 0.0
    platform = match_platform(url, platforms) or {}
    platform_id = row.get('platform_id') or platform.get('platform_id') or 'manual'
    web_name = row.get('web_name') or platform.get('web_name') or 'plugin'
    domain = row.get('domain') or platform.get('domain') or _domain_from_url(url)
    logger.info(
        '开始处理 manual_id=%s platform_id=%s html_len=%s url=%s',
        manual_id, platform_id, len(row.get('origin_html') or ''), url[:120],
    )

    logger.info('manual_id=%s 步骤1/4: LLM 抽取 HTML…', manual_id)
    t0 = time.monotonic()
    extracted = extract_article_with_llm(row['origin_html'], url, page_title=row.get('page_title'))
    total_cost += extracted.get('cost') or 0.0
    title = extracted['title']
    content = extracted['content']
    publish_date = extracted.get('publish_date') or datetime.now().replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    pic_set = extracted.get('pic_set') or ''
    logger.info(
        'manual_id=%s 步骤1/4完成: 耗时=%.1fs cost=%s title=%s content_len=%s',
        manual_id, time.monotonic() - t0, extracted.get('cost'), title[:80], len(content),
    )

    logger.info('manual_id=%s 步骤2/4: 标题分类…', manual_id)
    t0 = time.monotonic()
    theme, classify_cost = classify_title(title)
    total_cost += classify_cost
    logger.info(
        'manual_id=%s 步骤2/4完成: 耗时=%.1fs theme=%s cost=%s',
        manual_id, time.monotonic() - t0, theme or '(空)', classify_cost,
    )

    logger.info('manual_id=%s 步骤3/4: 摘要/关键词/国家…', manual_id)
    t0 = time.monotonic()
    summary = summarize_content(content)
    total_cost += summary['cost']
    logger.info(
        'manual_id=%s 步骤3/4完成: 耗时=%.1fs cost=%s title_zh=%s',
        manual_id, time.monotonic() - t0, summary['cost'], summary['title_translate'][:80],
    )

    logger.info('manual_id=%s 步骤4/4: 写入 list_task/news_detail/formal_news…', manual_id)
    news_id, created = allocate_news_id(platform_id, url, title, main_classify=theme or '')
    if not created:
        logger.warning('链接已存在 list_task id=%s，将覆盖后续加工结果 url=%s', news_id, url)

    keyword = _join_list(summary['keywords'])
    extract_country = _join_list(summary['countries'])
    detail_fields = {
        'platform_id': platform_id,
        'title': title[:255],
        'title_translate': summary['title_translate'],
        'link': url,
        'content': content,
        'pic_set': pic_set,
        'publish_date': publish_date,
        'abstract_state': 1,
        'abstract': summary['abstract'],
        'translate_state': 1,  # 全文翻译已废弃，直接标记完成
        'translate': None,
        'classify_state': 0,
        'main_classify': theme or '',
        'classify': theme or '',
        'keyword_state': 1,
        'keyword': keyword,
        'country_state': 1,
        'extract_country': extract_country,
        'edit_state': 2,  # 用户默认达标，直接进入 formal
        'feature_state': 0,  # 不写向量
        'cost': round(total_cost, 8),
    }
    upsert_news_detail(news_id, detail_fields)
    update_list_task_meta(
        news_id,
        title_translate=summary['title_translate'],
        main_classify=theme or '',
        cost=round(total_cost, 8),
    )
    upsert_formal_news(
        news_id,
        {
            'platform_id': platform_id,
            'web_name': (web_name or '')[:50],
            'domain': (domain or '')[:255],
            'title': title[:255],
            'title_translate': summary['title_translate'],
            'publish_date': publish_date,
            'link': url,
            'content': content,
            'pic_set': pic_set,
            'abstract': summary['abstract'],
            'translate': None,
            'classify': theme or '',
            'main_classify': theme or '',
            'keyword': keyword,
            'extract_country': extract_country,
        },
        ingest_source=INGEST_PLUGIN,
    )
    logger.info('manual_id=%s 步骤4/4完成: news_id=%s created=%s', manual_id, news_id, created)
    return {'news_id': news_id, 'cost': round(total_cost, 8), 'title': title, 'theme': theme}


def run_once(platforms=None):
    platforms = platforms if platforms is not None else list_platforms()
    row = claim_next_pending()
    if not row:
        return None
    logger.info('抢到 pending 任务 manual_id=%s url=%s', row['id'], (row.get('url') or '')[:120])
    try:
        result = process_row(row, platforms)
        mark_manual(row['id'], STATUS_DONE, news_id=result['news_id'])
        logger.info(
            '手动任务完成 manual_id=%s news_id=%s cost=%s theme=%s title=%s',
            row['id'], result['news_id'], result['cost'], result.get('theme') or '(空)',
            result['title'][:80],
        )
        return result
    except Exception as exc:
        logger.exception('手动任务失败 manual_id=%s', row['id'])
        mark_manual(row['id'], STATUS_FAILED, error_message=str(exc))
        return {'status': 'error', 'manual_id': row['id'], 'message': str(exc)}


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(levelname)s-%(asctime)s] %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.getenv('MANUAL_LOG_FILE', 'manual_submit.log'), encoding='utf-8'),
        ],
    )
    interval = float(os.getenv('MANUAL_POLL_SECONDS', '5'))
    idle_log_seconds = float(os.getenv('MANUAL_IDLE_LOG_SECONDS', '60'))
    validate_model_config()
    ensure_schema()
    logger.info('手动提交 worker 启动，每 %s 秒扫描 pending 任务', interval)
    platforms = list_platforms()
    logger.info('已加载平台数=%s', len(platforms))
    last_platform_refresh = time.monotonic()
    last_idle_log = time.monotonic()
    while True:
        started = time.monotonic()
        if time.monotonic() - last_platform_refresh > 300:
            platforms = list_platforms()
            last_platform_refresh = time.monotonic()
            logger.info('已刷新平台列表，平台数=%s', len(platforms))
        result = run_once(platforms)
        # 有任务则立刻继续抢下一条；无任务再按间隔休眠。
        if result is None:
            if time.monotonic() - last_idle_log >= idle_log_seconds:
                logger.info('暂无 pending 任务，继续每 %s 秒扫描…', interval)
                last_idle_log = time.monotonic()
            elapsed = time.monotonic() - started
            time.sleep(max(0.0, interval - elapsed))
        else:
            last_idle_log = time.monotonic()


if __name__ == '__main__':
    main()

