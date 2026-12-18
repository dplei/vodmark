# 离线评测

只使用已获准的本地材料，清单、原始媒体、图标库和报告均放在仓库外。中心的短期样本不会自动加入评测集。先运行合成回归，再用匿名标注评估实际效果。工具不会调用模型或读取 API 密钥。

```bash
uv run --extra dev pytest -q tests/test_evaluate.py
uv run python -m vodmark.evaluate /samples/parts.json --index /samples/lol.npz --workers 2 > /samples/report.json
```

没有图标库时，去掉 `--index`，清单只放视频。视频需要 FFmpeg 和 ffprobe。图片使用节点裁剪后的等高 HUD JPEG，最多 12 行、512 KiB。图标库准备见[部署说明](deployment.md)。

## 最小清单

```json
[
  {"id":"p1","group":"session1","split":"tune","video":"p1.flv","quality":"clear",
   "games":[{"start_sec":30,"end_sec":1200,"champion":"Jayce","continues_to_next_part":true}],
   "other":[{"start_sec":0,"end_sec":30,"label":"queue"}]},
  {"id":"p2","group":"session1","split":"tune","video":"p2.flv",
   "games":[{"start_sec":0,"end_sec":220,"champion":"Jayce","continues_from_prev_part":true}]},
  {"id":"p3","group":"session2","hud":"stack.jpg","rows":["Sylas","Jayce",null]}
]
```

- 路径相对清单，使用可信本地文件。每个分 P 仅出现一次。按同场录播分组，组内不得混用调参集 `tune` 与留出集 `holdout`（默认）。拒绝重复媒体摘要。首次运行会计算完整 SHA-256，之后可填入 `sha256` 核对。大文件散列耗时单独排除。
- `games` 按分 P 内的秒数升序，列出全部本人对局，纯负样本填空数组。英雄使用 Riot ID。两端跨 P 标志默认 false。可用 `other` 标注排队、其他游戏、录像、观战等非目标区间，遮挡情况写在 `quality`。HUD 按从上到下列 ID，非 LOL 行填 null。
- 默认禁用模型。已脱敏的离线回答可在样本内附加 `"replay":{"source":"mock","indices":[1],"games":[{"index":1,"is_lol":true,"champion_en":"Jayce","champion_zh":"杰斯"}],"tokens":75}`。真实回答回放用 `source: "replay"`。indices 必须等于本次漏识的零基时间轴下标，回答 index 从 1 开始。失败可将 games 换成 `"error":"vlm_upstream_502"`。只允许使用对应版本、同一材料的回答。
- 已有实测数据可独立填写 `"observed":{"status":"partial","reason":"vlm_upstream_502","hud_rows":2,"sent_rows":1,"call_error":true,"rejected_rows":0,"lease_timeout":false}`。仅统计实际发送行，非占额数。发送过须填 call_error。可附 tokens、read_bytes、temp_bytes、rss_bytes、cpu_sec、extract_sec、resolve_sec；未取得的测量值省略。仅在 observed 汇总，按 split 分开，不从离线回放推算线上费用。

## 看报告

`groups` 按数据集、输入类型和模型模式分组，`samples` 供逐条检查。比率附分子 n 和分母 d，分母为零时 value 为 null。时间轴按 IoU ≥ 0.8 一对一最大匹配，跨 P 两端分别计分。非目标误收统计与 other 重叠的未匹配预测段，每段只计一次。HUD 不计算定位指标。

直出率分母为有效 HUD 行，直出准确率分母为直出行。有名准确率包括误报，全部对局准确率把漏局、失败、空名也计入分母。禁用模型时未命中会按中心规则返回 partial 或 failed，采集状态另见 extraction_statuses。fallback_needed 表示未命中行比例。

耗时按最近秩给 P50/P95，CPU 秒包括已退出的子进程。frame_extraction 累计工作线程耗时，与 coarse_scan 等有重叠。进程峰值 RSS 是整个评测进程的高水位，不含 FFmpeg 子进程。工具串行处理分 P；并发、冷启动、一小时大文件请分别建清单和报告。保留提交号、硬件和资源限制、索引摘要、模型与 Prompt 版本及样本生成种子。没有实测读写量、租约或调用数据时保留缺口。合成回归不能证明线上准确率。
