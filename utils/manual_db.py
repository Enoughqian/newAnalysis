"""MySQL helpers for plugin manual-submit ingestion."""
from datetime import datetime

import mysql.connector

from config import DB_CONFIG


STATUS_PENDING = 0
STATUS_PROCESSING = 1
STATUS_DONE = 2
STATUS_FAILED = 3
INGEST_PLUGIN = 'plugin'
INGEST_SCHEDULER = 'scheduler'


def connect():
    return mysql.connector.connect(**DB_CONFIG)


def ensure_schema(conn=None):
    """Create manual origin table and add formal_news.ingest_source if missing."""
    own = conn is None
    conn = conn or connect()
    try:
        cur = conn.cursor()
        try:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS `news_manual_origin` (
                  `id` BIGINT NOT NULL AUTO_INCREMENT,
                  `url` VARCHAR(1024) NOT NULL,
                  `page_title` VARCHAR(512) DEFAULT NULL,
                  `origin_html` LONGTEXT NOT NULL,
                  `platform_id` VARCHAR(255) DEFAULT NULL,
                  `web_name` VARCHAR(50) DEFAULT NULL,
                  `domain` VARCHAR(255) DEFAULT NULL,
                  `submitter` VARCHAR(100) DEFAULT NULL,
                  `status` TINYINT NOT NULL DEFAULT 0,
                  `news_id` INT DEFAULT NULL,
                  `error_message` TEXT DEFAULT NULL,
                  `retry_count` INT NOT NULL DEFAULT 0,
                  `create_time` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                  `update_time` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                  PRIMARY KEY (`id`),
                  KEY `idx_manual_status_ctime` (`status`, `create_time`)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
                """
            )
            cur.execute(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'formal_news' "
                "AND COLUMN_NAME = 'ingest_source'"
            )
            if cur.fetchone()[0] == 0:
                cur.execute(
                    "ALTER TABLE `formal_news` ADD COLUMN `ingest_source` VARCHAR(32) "
                    "NOT NULL DEFAULT 'scheduler' COMMENT 'scheduler=定时执行, plugin=插件手动提交' "
                    "AFTER `extract_country`"
                )
            conn.commit()
        finally:
            cur.close()
    finally:
        if own:
            conn.close()


def insert_manual_origin(url, origin_html, page_title=None, submitter=None,
                         platform_id=None, web_name=None, domain=None, conn=None):
    own = conn is None
    conn = conn or connect()
    try:
        cur = conn.cursor()
        try:
            cur.execute(
                """
                INSERT INTO news_manual_origin
                  (url, page_title, origin_html, platform_id, web_name, domain, submitter, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (url[:1024], (page_title or '')[:512] or None, origin_html,
                 platform_id, web_name, domain, submitter, STATUS_PENDING),
            )
            conn.commit()
            return cur.lastrowid
        finally:
            cur.close()
    finally:
        if own:
            conn.close()


def claim_next_pending(conn=None):
    """Atomically move one pending row to processing and return it."""
    own = conn is None
    conn = conn or connect()
    try:
        cur = conn.cursor(dictionary=True)
        try:
            conn.start_transaction()
            cur.execute(
                "SELECT id FROM news_manual_origin WHERE status = %s "
                "ORDER BY id ASC LIMIT 1 FOR UPDATE",
                (STATUS_PENDING,),
            )
            row = cur.fetchone()
            if not row:
                conn.commit()
                return None
            cur.execute(
                "UPDATE news_manual_origin SET status = %s, error_message = NULL, "
                "update_time = %s WHERE id = %s AND status = %s",
                (STATUS_PROCESSING, datetime.now(), row['id'], STATUS_PENDING),
            )
            if cur.rowcount != 1:
                conn.rollback()
                return None
            cur.execute("SELECT * FROM news_manual_origin WHERE id = %s", (row['id'],))
            claimed = cur.fetchone()
            conn.commit()
            return claimed
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()
    finally:
        if own:
            conn.close()


def mark_manual(row_id, status, news_id=None, error_message=None, conn=None):
    own = conn is None
    conn = conn or connect()
    try:
        cur = conn.cursor()
        try:
            if status == STATUS_FAILED:
                cur.execute(
                    "UPDATE news_manual_origin SET status = %s, error_message = %s, "
                    "retry_count = retry_count + 1, news_id = COALESCE(%s, news_id), "
                    "update_time = %s WHERE id = %s",
                    (status, (error_message or '')[:2000], news_id, datetime.now(), row_id),
                )
            else:
                cur.execute(
                    "UPDATE news_manual_origin SET status = %s, error_message = %s, "
                    "news_id = COALESCE(%s, news_id), update_time = %s WHERE id = %s",
                    (status, error_message, news_id, datetime.now(), row_id),
                )
            conn.commit()
        finally:
            cur.close()
    finally:
        if own:
            conn.close()


def list_platforms(conn=None):
    own = conn is None
    conn = conn or connect()
    try:
        cur = conn.cursor(dictionary=True)
        try:
            cur.execute(
                "SELECT platform_id, web_name, domain FROM platform_info WHERE state = 1 OR state IS NULL"
            )
            return cur.fetchall()
        finally:
            cur.close()
    finally:
        if own:
            conn.close()


def find_list_task_by_link(link, conn=None):
    own = conn is None
    conn = conn or connect()
    try:
        cur = conn.cursor(dictionary=True)
        try:
            cur.execute("SELECT id, tag, status FROM list_task WHERE link = %s LIMIT 1", (link[:255],))
            return cur.fetchone()
        finally:
            cur.close()
    finally:
        if own:
            conn.close()


def allocate_news_id(platform_id, link, title, main_classify='', conn=None):
    """Insert list_task to obtain the shared auto-increment id used by news_detail/formal_news."""
    own = conn is None
    conn = conn or connect()
    now = datetime.now()
    try:
        cur = conn.cursor()
        try:
            existing = find_list_task_by_link(link, conn=conn)
            if existing:
                return existing['id'], False
            cur.execute(
                """
                INSERT INTO list_task
                  (platform_id, link, title, title_translate, country, institution,
                   classify, main_classify, tag, status, cost, create_time, update_time)
                VALUES (%s, %s, %s, '', '', '', NULL, %s, 1, 1, 0, %s, %s)
                """,
                (platform_id, link[:255], (title or '')[:255], main_classify or '', now, now),
            )
            conn.commit()
            return cur.lastrowid, True
        finally:
            cur.close()
    finally:
        if own:
            conn.close()


def upsert_news_detail(news_id, fields, conn=None):
    own = conn is None
    conn = conn or connect()
    now = datetime.now()
    try:
        cur = conn.cursor()
        try:
            cur.execute("SELECT unique_id FROM news_detail WHERE unique_id = %s", (news_id,))
            exists = cur.fetchone() is not None
            payload = {
                'platform_id': fields.get('platform_id'),
                'title': fields.get('title'),
                'title_translate': fields.get('title_translate'),
                'link': fields.get('link'),
                'content': fields.get('content'),
                'pic_set': fields.get('pic_set') or '',
                'publish_date': fields.get('publish_date'),
                'country': fields.get('country') or '',
                'abstract_state': fields.get('abstract_state', 0),
                'abstract': fields.get('abstract'),
                'translate_state': fields.get('translate_state', 1),
                'translate': fields.get('translate'),
                'classify_state': fields.get('classify_state', 0),
                'main_classify': fields.get('main_classify') or '',
                'classify': fields.get('classify'),
                'keyword_state': fields.get('keyword_state', 0),
                'keyword': fields.get('keyword'),
                'country_state': fields.get('country_state', 0),
                'extract_country': fields.get('extract_country'),
                'edit_state': fields.get('edit_state', 0),
                'feature_state': fields.get('feature_state', 0),
                'cost': fields.get('cost', 0.0),
                'update_time': now,
            }
            if exists:
                sets = ', '.join(f'`{k}` = %s' for k in payload)
                cur.execute(
                    f"UPDATE news_detail SET {sets} WHERE unique_id = %s",
                    list(payload.values()) + [news_id],
                )
            else:
                cols = ['unique_id', 'create_time'] + list(payload)
                placeholders = ', '.join(['%s'] * len(cols))
                col_sql = ', '.join(f'`{c}`' for c in cols)
                cur.execute(
                    f"INSERT INTO news_detail ({col_sql}) VALUES ({placeholders})",
                    [news_id, now] + list(payload.values()),
                )
            conn.commit()
        finally:
            cur.close()
    finally:
        if own:
            conn.close()


def upsert_formal_news(news_id, fields, ingest_source=INGEST_PLUGIN, conn=None):
    own = conn is None
    conn = conn or connect()
    now = datetime.now()
    try:
        cur = conn.cursor()
        try:
            cur.execute("SELECT id FROM formal_news WHERE id = %s", (news_id,))
            exists = cur.fetchone() is not None
            payload = {
                'platform_id': fields.get('platform_id'),
                'web_name': fields.get('web_name'),
                'domain': fields.get('domain'),
                'title': fields.get('title'),
                'title_translate': fields.get('title_translate'),
                'publish_date': fields.get('publish_date'),
                'link': (fields.get('link') or '')[:255],
                'content': fields.get('content'),
                'pic_set': (fields.get('pic_set') or '')[:255],
                'abstract': fields.get('abstract'),
                'translate': fields.get('translate'),
                'classify': fields.get('classify'),
                'main_classify': fields.get('main_classify') or '',
                'keyword': fields.get('keyword'),
                'extract_country': fields.get('extract_country'),
                'ingest_source': ingest_source,
                'update_time': now,
            }
            if exists:
                sets = ', '.join(f'`{k}` = %s' for k in payload)
                cur.execute(
                    f"UPDATE formal_news SET {sets} WHERE id = %s",
                    list(payload.values()) + [news_id],
                )
            else:
                cols = ['id'] + list(payload)
                placeholders = ', '.join(['%s'] * len(cols))
                col_sql = ', '.join(f'`{c}`' for c in cols)
                cur.execute(
                    f"INSERT INTO formal_news ({col_sql}) VALUES ({placeholders})",
                    [news_id] + list(payload.values()),
                )
            conn.commit()
        finally:
            cur.close()
    finally:
        if own:
            conn.close()


def update_list_task_meta(news_id, title_translate=None, main_classify=None, cost=None, conn=None):
    own = conn is None
    conn = conn or connect()
    try:
        cur = conn.cursor()
        try:
            cur.execute(
                """
                UPDATE list_task
                SET title_translate = COALESCE(%s, title_translate),
                    main_classify = COALESCE(%s, main_classify),
                    cost = COALESCE(%s, cost),
                    tag = 1, status = 1, update_time = %s
                WHERE id = %s
                """,
                (title_translate, main_classify, cost, datetime.now(), news_id),
            )
            conn.commit()
        finally:
            cur.close()
    finally:
        if own:
            conn.close()
