# VodMark v2 部署与联调

主分支发布 linux/amd64 镜像 `ghcr.io/dplei/vodmark:sha-<完整提交号>` 和 `latest`。现有中继另行同步至阿里云 ACR 的 `peari/vodmark`。记录当前和上一版镜像摘要，按固定版本部署。镜像发布不会替你切换正在运行的服务。

两个 HTTP 服务均无内置鉴权。仅在同机回环或隔离的容器网络使用，不向公网发布端口。以下命令从仓库根目录执行，宿主机需有 FFmpeg、ffprobe 和 Python 3.12。容器内使用镜像自带的 `vodmark` 命令，无需 uv。

## 中心

1. 优先复用已有只读 Data Dragon 索引。需新建时，先在允许联网的准备环境中指定实际存在的完整补丁版本，执行 `uv run python -m vodmark.icons build "$PATCH" /index/lol.npz`。输出目录须存在。将文件只读挂载到中心。启动会校验维度、唯一性及 Jayce/杰斯、Sylas/塞拉斯等固定映射。失败时检查中文字段和版本，勿降低阈值。
2. 从 [center.example.json](../deploy/center.example.json) 复制一份到仓库外。把 `index` 和 `data_dir` 改成服务可见路径。使用专用、可写、持久化的本地目录，一次只运行一个中心实例。进程会将目录权限设为 0700，切勿指向共享目录。容器用户为 vodmark。中心不挂录播目录。
3. 本地启动可用 CLI 覆盖示例中的路径。示例假设已准备好 `/index/lol.npz` 和专用目录 `/data`。

```bash
uv sync --frozen --extra dev
uv run vodmark center --config deploy/center.example.json --index /index/lol.npz --data-dir /data
```

容器启动参数为 `vodmark center --host 0.0.0.0 --config /config/center.json`。配置只读挂载，默认端口 8091。仅启用模型时才允许中心访问指定上游。替换占位的 `vlm.base_url` 和 `vlm.model`，将 `vlm.enabled` 设为 true，只向中心进程注入 `VODMARK_CENTER_VLM_API_KEY`。不要将密钥放入 JSON、镜像、命令行或节点。使用可信 HTTPS OpenAI 兼容地址，客户端自动补全 `/chat/completions`，不跟随重定向。默认单次模型预算 30 秒，总请求预算 50 秒。

每日配额默认 UTC+8 自然日 500 次，0 禁止调用。仅未命中的 HUD 行可送模。按 part_id 持久化占额后只发一次，502、超时或结果不明时不退额、不重发。已结束的失败也会重放。无模型时可能得到 partial 或 failed，已确认结果仍保留。详情和样本保留最多 14 天、合计最多 500 MiB，数据库页、日志和长期去重摘要另计。清理后旧请求返回 result_expired。更换索引或启用模型不会重算旧分 P。

## 节点

每个录制节点运行一份，挂载只读录播目录，路径必须与调用方传入的绝对路径一致。无需图标库、密钥或外网。镜像默认角色是节点，但 v2 必须显式设置允许目录。

```bash
uv run vodmark serve --host 127.0.0.1 --port 8090 --allowed-dir /rec --workers 2 --max-concurrency 1
```

隔离网络内的容器可将 host 改为 0.0.0.0。录播挂载使用 `/rec:/rec:ro`，另留可写临时空间。节点默认预算 40 秒，调用方租约建议至少 45 秒。短片有可靠跨 P 证据时仍可输出区间。健康检查通过后还需验证一次实际文件读取。

## 联调

已装开发依赖时，以下测试会生成两局之间带等待空档的临时 MP4 和合成图标索引，启动节点、中心及模拟上游，验证新旧报文、英雄行映射与重复请求。无需生产服务、密钥或真实样本。确认测试实际运行，缺 FFmpeg 时会跳过。

```bash
uv run --extra dev pytest -q -rs tests/test_center.py::test_node_to_center_roundtrip
```

手动联调时使用独立测试数据目录和关闭模型的配置。以下示例需要 curl、jq 和已获准的本地录播。把路径、实际录制秒数和测试编号替换成同一个分 P 的值。测试包含图片，保存在临时目录并在退出时清除。

```bash
set -eu
node=http://127.0.0.1:8090
center=http://127.0.0.1:8091
curl -fsS "$node/health"
curl -fsS "$center/health"
d=$(mktemp -d)
trap 'rm -rf -- "$d"' EXIT
curl -fsS --max-time 45 -H 'Content-Type: application/json' \
  -d '{"profile":"lol","video_path":"/rec/sample.flv"}' "$node/v2/extract" > "$d/extraction.json"
jq '{status,reason,timeline}' "$d/extraction.json"
if jq -e '.status == "ready"' "$d/extraction.json" >/dev/null; then
  jq -c '{part_id:"demo-p1",profile:"lol",duration_sec:3600,extraction:.}' \
    "$d/extraction.json" > "$d/request.json"
  curl -fsS --max-time 60 -H 'Content-Type: application/json' \
    --data-binary @"$d/request.json" "$center/v2/resolve"
fi
```

节点 skipped 或 failed 不向中心提交。ready 的 extraction 原样封装，整包上限 768 KiB。重放要用相同请求文件；不同材料复用同一编号可能返回 part_conflict。业务失败也可为 HTTP 200，检查 status 和 reason。中心 failed 或空结果时保留节点基础时间轴。跨 P 合并、章节及简介在 Lubic 侧验收。

## 升级与回滚

1. 先启动新中心，验证健康、旧版二进制 JPEG 加 X-Hud-Rows 的 `/v1/identify` 及 `/v2/resolve`。可先关闭 VLM。旧图标服务与新中心不要同时占用同一监听端口。
2. 逐台更新节点，验证 `/v1/extract` 与 `/v2/extract`。旧客户端仍走 v1。之后由 Lubic 会话安排总控、Agent 切换并确认旧队列处理正常。
3. 回滚按 Agent、总控、节点、中心的顺序，先停止新任务并等待在途完成，再换回原镜像和配置。中心收到终止信号后默认等待 10 秒，超时的已占额任务重启后可能结为 vlm_outcome_unknown。保留当前中心卷，不删除、不回退旧快照，不让新旧中心并写。旧版图标服务无需打开该卷。状态异常时先停模型调用并核对挂载，禁止用空卷继续计费。
4. 用[离线评测](evaluation.md)检查获准的真实样本。发布镜像、部署容器和跨项目联调分别验收。
