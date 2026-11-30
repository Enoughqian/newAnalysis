-- 插件手动提交的原始 H5（不写入 news_origin）
CREATE TABLE IF NOT EXISTS `news_manual_origin` (
  `id` BIGINT NOT NULL AUTO_INCREMENT,
  `url` VARCHAR(1024) NOT NULL,
  `page_title` VARCHAR(512) DEFAULT NULL,
  `origin_html` LONGTEXT NOT NULL,
  `platform_id` VARCHAR(255) DEFAULT NULL,
  `web_name` VARCHAR(50) DEFAULT NULL,
  `domain` VARCHAR(255) DEFAULT NULL,
  `submitter` VARCHAR(100) DEFAULT NULL,
  `status` TINYINT NOT NULL DEFAULT 0 COMMENT '0=pending,1=processing,2=done,3=failed',
  `news_id` INT DEFAULT NULL COMMENT '写入 list_task/news_detail/formal_news 的共用 id',
  `error_message` TEXT DEFAULT NULL,
  `retry_count` INT NOT NULL DEFAULT 0,
  `create_time` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `update_time` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  KEY `idx_manual_status_ctime` (`status`, `create_time`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

-- 入库来源：scheduler=定时流水线，plugin=插件手动提交（已有行默认定时）
-- 若列已存在会报错，可忽略；运行时 ensure_schema() 会先检查再添加。
-- ALTER TABLE `formal_news`
--   ADD COLUMN `ingest_source` VARCHAR(32) NOT NULL DEFAULT 'scheduler'
--   COMMENT 'scheduler=定时执行, plugin=插件手动提交'
--   AFTER `extract_country`;
