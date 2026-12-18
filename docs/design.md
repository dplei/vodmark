# vodmark 架构设计文档

> 本文保留 v1 历史设计。当前双角色部署、短片续局和模型策略见 [v2 设计](v2-design.md) 与[部署说明](deployment.md)。

## 1. 目标与原则

`vodmark` 是一个独立的录播章节与对局元信息识别工具，首批面向英雄联盟（LOL）直播录播，解决两个核心问题：

1. **对局边界定位（`start`–`end`）**：自动找出 1 小时级录播中的每一局起止时间，输出结构化 JSON 与 B 站简介空降时间戳。
2. **英雄识别（可选）**：识别每一局主播使用的英雄名称，丰富章节信息。

设计约束：
- **极快、极省 Token**：边界定位 **0 Token**（纯本地 3–10 秒）；英雄识别将整期所有对局的底部 HUD 裁剪拼成 **1 张小图**，整期视频仅调 **1 次** 轻量多模态模型（~400 Token）。
- **与录播系统解耦**：不耦合进 Lubic 核心代码，通过 CLI / HTTP 协议对接。
- **不阻塞主链路、不误删原片、不撑爆磁盘**。

---

## 2. 识别管线

### 2.1 前置过滤
- 默认跳过短片（`min_duration_sec = 600`，即 10 分钟以下），直接返回 `skipped: true`。
- 对跨 P 对局的尾巴短片（如 P2 仅 8 分钟收尾），起点和英雄已在上一个长分片末尾识别出，跳过短片不影响观众空降体验。

### 2.2 本地 1080p 管线（推荐，高精度）
1. **极速粗扫**：`ffmpeg -nostdin -ss <ts> -i <video> -frames:v 1` 并发跳读关键帧（步长 60–120s）。所有子进程强制 `stdin=DEVNULL` 与单次 `max_timeout`（防止 `SIGTTIN` 挂起或坏片卡死）。
2. **时钟反推聚类（0 Token）**：
   - 裁剪右上角游戏时钟区域（`x: 90%–100%, y: 0%–6%`），用本地轻量 OCR（`rapidocr-onnxruntime`）读取 `MM:SS`。
   - 对每个命中点计算 `inferred_start = video_ts - game_clock_sec`。同一局内该值几乎为常数（实测 0 秒抖动），做 1D 聚类（容差 15s，最少 2 个采样点）即可准确得出局数与精确开局时间，并天然免疫中途切屏、阵亡灰屏或商城遮挡。
   - 若某主播画面完全遮挡右上角时钟，自动回退至底部 HUD 绿/蓝血条像素启发式（校验水平窄带状绿条与深色 HUD 边框，过滤绿桌布/满屏草地等非 LOL 画面）。
3. **局部二分精修结束时间**：在每局最后一个命中点后的 `[last_ts, min(duration, last_ts + step)]` 区间内做 5–6 次二分 seek，将结束时间收敛到 ±1–2 秒；`clock_ocr` 分段精修时优先以右上角时钟为准，避免赛后立刻切屏到绿底画面拉长结束时间。
4. **HUD 裁剪拼图 + 单次 VLM（可选）**：
   - 每局取中段干净帧，裁剪底部中央 HUD（`x: 28%–70%, y: 81%–100%`，包含头像 + 被动/Q/W/E/R 技能图标 + 召唤师技能）。
   - 技能图标几乎不随皮肤变化，且极少被左下/右下摄像头遮挡。
   - 将所有局的裁剪条纵向拼成 1 张 JPEG（< 100 KB），通过 OpenAI 兼容 `/chat/completions` 接口一次识别全部对局英雄，并按条校验 `is_lol` 拒识非 LOL 玩家视角画面（如其他游戏、桌面/聊天或比赛 OB 视角，判 `false` 时自动剔除该分段）。

### 2.3 B 站雪碧图管线（存量老稿补标，免下载视频）
- 调用 B 站公开 `videoshot` 接口拉取进度条预览雪碧图（1 小时仅 ~5 MB，`480×270`，每 6 秒 1 帧）。
- `480×270` 分辨率下右上角时钟无法 OCR、英雄技能图标过糊易误判，但底部 HUD 血蓝条像素启发式可在 < 1 秒内以 ±6–12 秒精度完成 0 Token 对局分段。

---

## 3. 两段式 CLI 协议（无密钥采集 + 集中识别）

为满足边缘录播节点（如 Lubic-Agent）**不存放任何 API Key**、原视频快速释放租约的安全要求，`vodmark` 提供两段式子命令，并保留一站式 `analyze`：

| 子命令 | 运行位置 | API Key | 职责与产出 |
| :--- | :--- | :--- | :--- |
| `vodmark serve` | 同机 Sidecar 容器（`./rec:/rec:ro`） | **无需**（0 Token） | 常驻预热 RapidOCR，暴露 `GET /health` 与 `POST /v1/extract`，限并发、受全局超时预算约束，直接返回 `segments` + `hud_strip_segment_indices` + `hud_jpeg_base64` |
| `vodmark extract <video>` | 边缘/录播机（不可信节点） | **无需**（0 Token） | FFmpeg 跳帧（支持 `--game` / `--workers` / `--timeout`）+ 本地时钟 OCR 聚类 + 二分精修 + 校验后裁剪拼接 HUD；输出标准 `segments.json` 与压缩后的纵向拼接 JPEG（`< 100 KB`） |
| `vodmark identify` | 总控/云端/T630（持密钥节点） | OpenAI 兼容 / KeyGW | 支持 `<hud_image> --games N` 独立识别，或 `--probe segments.json` 自动读取拼图路径并按 `hud_strip_segment_indices` 映射回填 `champion` / `champion_en` / `vlm_tokens`；支持 `--format json\|bilibili` |
| `vodmark analyze <video\|bvid>` | 个人本机 | 仅 `--vlm` 时需要 | 一站式分析（向后兼容） |

### 3.1 `segments.json` 标准 Schema（`schema_version: "1.0"`）

```json
{
  "schema_version": "1.0",
  "source": "/path/to/recording.mp4",
  "source_type": "local",
  "duration_sec": 3600,
  "game": "lol",
  "skipped": false,
  "skip_reason": null,
  "elapsed_sec": 4.12,
  "vlm_tokens": null,
  "hud_image_path": "/path/to/out/hud.jpg",
  "hud_strips_count": 2,
  "hud_strip_segment_indices": [1, 2],
  "segments": [
    {
      "index": 1,
      "start_sec": 356,
      "end_sec": 1284,
      "confidence": 1.0,
      "detection_method": "clock_ocr",
      "champion": null,
      "champion_en": null,
      "continues_from_prev_part": false,
      "continues_to_next_part": false,
      "sample_count": 16
    }
  ]
}
```

- `hud_strip_segment_indices` 显式声明纵向拼图自上而下第 `k` 条对应的 `segment.index`（例如第 1 局抽帧失败只截到第 2 局时为 `[2]`），下游 VLM 回填时按此映射表对齐；旧版 JSON 无此字段时自动回退按 `segment.index` 匹配。
- `continues_from_prev_part` 标识该局是否为上一分 P 的跨 P 续局（时钟反推 `< 0` 或首帧即已在局内）。
- 短片（`< min_duration_sec`）或空局（`segments: []`）时：`hud_image_path` 为 `null`、`hud_strips_count` 为 `0`、`hud_strip_segment_indices` 为 `[]`；下游 `identify --probe` 自动跳过 VLM 调用（0 Token）。
- 若拼图文件被搬运到总控的其他路径，可通过 `vodmark identify /server/hud.jpg --probe /server/segments.json` 覆盖 JSON 中的 `hud_image_path`。

### 3.2 Sidecar HTTP 协议与 Docker 部署

`vodmark serve --host 127.0.0.1 --port 8090 --workers 2`（默认仅监听本机回环地址，可选 `--allowed-dir /rec` 限制允许读取的视频根目录）使用 Python 标准库 `ThreadingHTTPServer`，不引入重型 Web 框架：

- `GET /health` → `200 OK` `{"status": "ok", "version": "0.1.0"}`
- `POST /v1/extract`：
  - 请求体 JSON：`{video_path, game="lol", min_duration_sec=600, coarse_step_sec=120, timeout_sec=45, max_hud_bytes=100000}`
  - 响应体 JSON（`200 OK`）：包含 `schema_version`、`game`、`duration_sec`、`skipped`、`skip_reason`、`segments`、`hud_strip_segment_indices`、`hud_jpeg_base64`（纯 base64 JPEG 或 `null`）。
  - 错误码：参数非法或路径越界 `400`、视频文件或路径不存在 `404`、服务停机中 `503`、内部超时或等待并发槽超时 `504`、其他异常 `500`。
- 容器镜像通过仓库根目录 `Dockerfile` 构建（`python:3.12-slim` + `ffmpeg` + `uv sync --frozen --no-dev`，非 root 用户运行，推荐以 `./rec:/rec:ro` 只读挂载录播目录、`-p 127.0.0.1:8090:8090` 仅绑定本机或同机 Compose 仅内网互通不暴露公网，并配置 `--allowed-dir /rec` 与 `cpus` / `mem_limit`）。

---

## 4. 与 Lubic-Agent 的集成协议（删除前门控）

为避免「先传 UPOS 再下载分析」的带宽浪费，未来接入录播机时采用**并行采集 + 删除前门控**：

```text
录播分片落盘
 ├── 时长 < 10 分钟 ──▶ 直接走原链路（跳过 vodmark）
 └── 时长 >= 10 分钟
      ├──▶ [主链路] 立刻开始上传 UPOS（不阻塞）
      └──▶ [旁路/Optional] 阶段1: `vodmark extract` 本地抽帧 + 0 Token 边界 + 裁剪拼图 (3–10s)
                │
                ├── 产出 segments.json + <100 KB 拼图后立刻释放本地文件租约
                │   （阶段2 `vodmark identify` 上报总控 / VLM 重试与原视频生命周期完全解耦）
                ▼
           [删除前门控] 等待 UPOS 完成 AND (阶段1完成 OR 阶段1超时 Fail-Open)
                │
                ▼
           向总控申请删除本地原视频
```

安全底线：
- **Optional 开关**：未开启时零额外开销，完全走原有上传/删除链路。
- **Fail-Open 硬超时**：阶段 1 设硬上限（如 45 秒），超时或报错直接终止子进程并放行删除，绝不因旁路异常导致录播机磁盘爆满。

---

## 5. LLM / VLM 部署架构原则

`vodmark` 代码层仅依赖标准 OpenAI 兼容接口（依次读取 `VODMARK_VLM_*`、`OPENAI_*`、`T630_KEYGW_*`），不绑定特定厂商或部署位置：

- **本地开发**：直接对接局域网 T630 KeyGW（OpenRouter 代理）。
- **云端生产（禁止将 T630 KeyGW 直接暴露到公网）**：
  - **模式 A（推荐，低延迟）**：分析服务部署在云主机（如腾讯云 NPM 反代 + Bearer Token 鉴权），配置独立、极低月预算封顶的 VLM Key（或国内直连多模态模型）。
  - **模式 B（零云端密钥）**：云端仅收任务与几十 KB 拼图，T630 沿用「只出站不入站」原则定时拉取待识别任务、本地调 KeyGW 后回写结果。

---

## 6. 实测基准（BV1RaUFzcEsW P1，60:00，1080p）

| 指标 | 雪碧图模式（`480×270`） | 本地 1080p 模式 |
| :--- | :--- | :--- |
| 数据量 | 5.4 MB（6 张雪碧图） | 本地磁盘（0 网络） |
| 边界耗时 | ~0.44s | ~9.6s（60s 步长；120s 步长可降至 4s 内） |
| 时钟 OCR 命中 | 0/60 | 47/47（100%，0 秒抖动） |
| 识别区间 | `05:54–21:12`, `26:54–59:48` | `05:56–21:24`, `26:59–59:58` |
| 英雄识别 | 不推荐（易误判） | 100% 清晰（两局均为岩雀·塔莉垭） |
