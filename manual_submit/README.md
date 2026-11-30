# 插件手动入库 Worker

扫描 `news_manual_origin` 中 `status=0` 的记录，立刻处理：

1. LLM 抽取 HTML → 纯文本标题/正文
2. 分类主题 + 摘要/标题翻译/关键词/国家
3. 写入 `list_task` / `news_detail`（`edit_state=0`，待运营在列表编辑后再推正式库）
4. 跳过全文翻译与向量；不自动写 `formal_news`

插件提交接口在 **newsSpider**：`POST /news_server/api/manual/submit`。Chrome 插件目录在仓库外：`../chrome_extension/`。

```bash
./run.sh manual-worker
# 或
.venv/bin/python manual_submit/worker.py
```

环境变量：`MANUAL_POLL_SECONDS`（默认 5）。
