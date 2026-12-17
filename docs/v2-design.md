# VodMark v2 架构审计与设计文档

本设计以 VodMark `bd14717` 和 Lubic `1de2909` 为审计基线。跨项目接口以 Lubic `docs/design/vodmark-v2.md` 为准，配合 `crates/proto/src/lib.rs`、`crates/agent/src/pipeline.rs`、`crates/controller/src/vodmark.rs` 核对。下文区分现有能力和计划实现的行为。原 `docs/design.md` 第 4-5 节的 Agent 短片预筛和部署设想不适用于 v2。

## 1. 目标与系统边界

### 1.1 核心目标

1. **独立演进**：VodMark 独立开发、测试、发布与运行，与 Lubic 仅通过版本化 HTTP/JSON 契约交互，后续接入新 `profile` 无需修改 Lubic 传输层。
2. **同镜像双角色**：同一 Docker 镜像按子命令运行无状态节点和有持久状态的中心：
   - **节点服务（Node）**：与 Lubic-Agent 同机部署，只读挂载录播目录，执行 0 Token 本地对局定位与 HUD 裁剪，**无模型密钥、无外呼**。
   - **中心服务（Center）**：部署在总控私网侧，只读挂载离线 Data Dragon 图标索引，执行「图标库高置信直出 + 未命中行按需 VLM 兜底」，独立管理模型凭据、提示词、配额、幂等与识别详情留存。
3. **平滑滚动兼容**：保留节点 `/v1/extract`、中心 `/v1/identify` 及全部既有 CLI 子命令；中心 `/v2/resolve` 兼容旧版 `/v1/extract` JSON、旧 Agent 1.0 上报报文与总控旧队列重建对象。

### 1.2 Lubic 与 VodMark 职责边界

依据 Lubic `docs/design/vodmark-v2.md` 及 `1de2909` 实际代码，双方按下表分工。

| 职责域 | Lubic（调度与传输面） | VodMark（采集与识别面） |
| :--- | :--- | :--- |
| 策略与路由 | 决定房间启用哪个 `profile`（`RoomTask.vodmark_game`），维护归属与每机限频（`AGENT_HOURLY_LIMIT = 60/h`） | 决定该 `profile` 的时长门槛、抽样步长、裁剪区域、算法与体积目标 |
| 文件与租约 | Agent 维护原视频删除前租约（`probe_leases`，硬超时 Fail-Open），总控只在队列中暂存识别材料，不新增留存副本 | 节点只读访问本地视频，在租约截止前释放或降级；中心独立留存 14 天 / 500 MiB 诊断详情与样本 |
| 协议与校验 | Agent 调节点 `POST /v2/extract` 并封装上报 `/v1/vod-probe`（总包 ≤ 768 KiB）；总控校验响应并调中心 `POST /v2/resolve` | 节点输出 `VodExtraction`（含基础 `timeline` 与私有 `payload`）；中心验证不可信 `payload` 并输出终态 `VodResolveResponse` |
| 合并与投稿 | 总控按 `continues_from_prev_part` / `continues_to_next_part` 跨 P 合并、拼接简介（上限 2000 字），失败时保留基础 `timeline` | 不感知稿件、分 P 合并、B 站账号或投稿逻辑 |
| 密钥与模型 | v2 链路不使用、不转发 VLM 密钥或提示词配置 | 仅中心持有模型凭据、提示词、思考强度与日配额；节点零密钥、零外呼 |

---

## 2. 现状审计、技术债务与复用矩阵

现有服务和 CLI 共用 Python 包，线上角色尚未覆盖 v2。

| 模块与代码依据 | 现状能力 | 已识别债务 / 缺口 | v2 处置 |
| :--- | :--- | :--- | :--- |
| `src/vodmark/server.py` (`L43-L405`) | stdlib `ThreadingHTTPServer`，支持 `GET /health`、`POST /v1/extract`、`--allowed-dir`、信号量并发控制、优雅停机取消子进程 | 1. 仅支持 `/v1/extract`；<br>2. `L302-L307`：`elapsed >= timeout_sec` 时直接抛弃已算出的部分结果返回 `504`；<br>3. 请求体允许调用方覆盖算法参数（`min_duration_sec` 等），v2 需由节点自身主导 | **复用骨架 + 新增 `/v2/extract`**，保留 `/v1/extract` 兼容 |
| `src/vodmark/ffmpeg.py` (`L79-L224`) | 进程组隔离（`start_new_session=True` + `killpg`）、`-nostdin`、`DEVNULL`、活动子进程表、`_flv_duration` 绝对时钟扣减 | 1. `_flv_duration` (`L79-L98`) 仅读末尾 4 字节 `PreviousTagSize`，尾截断/±1 字节/损坏或非媒体 tag 时失效；<br>2. `probe_duration` (`L151-L155`) 若 `ffprobe` 返回 `0` 或 `0.0`，无法经 `_flv_duration` 恢复，返回 `0`，上游误判为短片 `skipped` | **重点改造**：增加有界 FLV 媒体标签扫描与交叉校验，时长未知抛明确失败错误 |
| `src/vodmark/sources/flv.py` (`L1-L91`) | `SparseFLV` 对 ≥ 512 MiB AVC FLV 做有界 8 MiB 窗口采样、首帧损坏恢复（`next_keyframe`） | 1. `open()` 依赖外部传入 `duration > 0`；<br>2. 仅支持 AVC（`0x17`），开启失败会走普通 seek，已开启后窗口找不到关键帧则记丢帧 | **复用主路径**，配合有界 FLV 时长扫描并在日志/诊断中显式暴露回退原因 |
| `src/vodmark/sources/local.py` (`L283-L572`) | 自适应粗扫（首尾优先 + 动态扩步长）、`reserve = min(8.0, total * 0.2)` 预算保留、局部二分精修、HUD 优先复用粗扫缓存帧、cgroup worker 限流 | 1. `L430-L434`：`duration < min_duration_sec` 未区分 `duration <= 0`（探针失败）与真实短片；<br>2. 节点服务 `POST /v2/extract` 尚未复用软预算降级避免 504；<br>3. `max_hud_bytes` 未结合外层 JSON 包裹核算 768 KiB 上限 | **复用核心管线**，修复 0 时长语义与软预算收敛 |
| `src/vodmark/games/lol.py` (`L1-L249`) | ROI 裁剪、绿/蓝血条启发式、1D 时钟聚类、HUD 纵向拼图与渐进压缩（`save_compact_hud_jpeg`） | `cluster_clock_observations` 产出的 `start_sec == end_sec`（单点边界或异常）未统一兜底满足 Lubic `0 <= start_sec < end_sec` 强约束 | **复用并补齐**时间轴输出规范化校验 |
| `src/vodmark/ocr.py` (`L1-L73`) | `RapidClockOCR` 单线程 ONNX 推理 + 互斥锁超时控制 | 高并发下多请求竞争同一 `_lock`，若 `max_concurrency > 1` 在低核机易引发 OCR 排队超时 | **复用**，节点默认并发收紧至与 CPU 匹配 |
| `src/vodmark/icons.py` (`L1-L248`) | Data Dragon 离线 `.npz` 构建与加载、多尺度 QWER 3-of-4 匹配（阈值 `0.78 / 0.12 / 3×0.68`）、混合命中裁剪未命中行、`/v1/identify` | 1. 单线程 `HTTPServer`（`L224`），无并发/无 `/health`/无优雅停机；<br>2. 仅做图标匹配，无 VLM 编排/幂等/配额/留存；<br>3. 导入 `cv2`、`numpy` 依赖 `rapidocr-onnxruntime` 传递引入，未在 `pyproject.toml` 显式声明 | **复用算法与索引格式**，抽离为独立中心服务并保留 `/v1/identify` 兼容 |
| `src/vodmark/vlm.py` (`L1-L288`) | OpenAI 兼容 `/chat/completions` 调用、含 `is_lol` 拒识 prompt、非贪婪 JSON 提取 | 1. 未支持 `reasoning_effort`；<br>2. 使用 `urllib.request.urlopen` 默认跟随重定向（存在 SSRF/凭据泄露风险）；<br>3. `HTTPError` 回显前 300 字节上游正文（`L185-L186`）；<br>4. 无可信英雄白名单校验，易放行幻觉译名 | **保留 CLI 兼容**，中心侧新建安全 VLM 客户端（吸收 Lubic `4513577` 护栏） |
| `src/vodmark/cli.py` / `models.py` / `formatter.py` | `analyze` / `extract` / `identify` / `serve` 四个 CLI 子命令与 `1.0` Schema | 缺少中心服务入口命令（`vodmark center`）与 v2 契约模型 | **全部保留兼容**，新增 `center` 子命令与 v2 数据模型 |
| `Dockerfile` / `pyproject.toml` | `python:3.12-slim` + `ffmpeg` + `uv`，非 root 用户 `vodmark` | 需支持同镜像切换节点/中心入口，并显式声明中心所需直接依赖（或验证 `uv.lock` 一致性） | **沿用单镜像**，CMD 保持节点默认，中心通过 `command` 覆盖 |

`icons.build` 使用 `list(data)` 与 `h["title"]` 构造平行的 `ids` 和 `names`。复用这份只读索引前必须验证实际版本的中文字段。用 Jayce/杰斯、Sylas/塞拉斯等固定条目核对显示名，另查全表 ID 唯一性、空名、名称冲突、向量顺序与维度。若旧库仅有称号或错配，须离线重建并校验后再启用 v2。不能靠字段名称推定匹配正确。构建用固定版本和原子替换，服务进程只读，不在线更新。

## 3. 配置归属、同镜像角色与部署隔离

### 3.1 配置归属表

| 归属方 | 配置项 | 来源与安全要求 |
| :--- | :--- | :--- |
| **Lubic Agent** (`deploy/agent.example.toml`) | `[vodmark]`: `enabled`, `endpoint` (`http://vodmark:8090`), `extract_timeout_sec` (`45`), `max_probe_bytes` (`786432`) | 仅控制连接与硬边界；旧算法字段（`min_duration_sec` 等）Agent 已忽略，交由 VodMark 节点管理 |
| **Lubic Controller** (`deploy/controller.example.toml`) | 顶层 `vodmark_local_url`（如 `http://vodmark-icons:8091`，自动归一化为 `/v2/resolve`，兼容 `/v1/identify` 后缀） | 仅可信配置文件读取，不走代理、不跟重定向；不读取旧模型凭据，不自动转发旧设置 |
| **VodMark Node** (`vodmark serve`) | 监听地址、端口 8090、并发、worker、只读根目录 | 不注入或解析任何 VLM 凭据，不外呼。随包发布版本化 LOL 策略，现有短片阈值 600 秒（v2 续局见 §7.3）、粗扫步长 120 秒、总预算 40 秒、JPEG 目标 100 KiB。仅旧接口接受旧参数 |
| **VodMark Center** (`vodmark center`) | 监听地址、端口 8091、只读索引、可写数据目录、并发、可信模型地址与模型名、可选推理强度、超时、日限额 | 模型默认关闭，显式启用才读取中心独立密钥。Prompt、图标阈值与校验规则随包发布。留存固定开启，不提供关闭选项 |

两者默认监听 `127.0.0.1`。算法改动只更新 VodMark 对应角色的镜像或中心索引，不要求到每台节点改配置。私有材料格式升级先让中心兼容旧版与新版，再滚动节点。

### 3.2 同镜像部署拓扑（无新增外部服务）

同一 `vodmark` 镜像通过覆盖容器启动命令运行两个隔离角色：

- **边缘录播机（Node Sidecar）**：
  - 启动命令：`vodmark serve --host 0.0.0.0 --port 8090 --workers 2 --max-concurrency 1 --allowed-dir /rec`
  - 挂载：`./rec:/rec:ro`（仅只读挂载录播目录，无持久化状态卷，临时目录用容器 `/tmp` 并在请求结束即删）。
  - 网络：仅与同机 Lubic-Agent 所在内部 Compose 网络互通，不对外暴露端口，无外网访问需求。
- **总控私网侧（Center Service）**：
  - 启动命令：`vodmark center --host 0.0.0.0 --port 8091 --index /index/lol.npz --data-dir /data`
  - 挂载：`/index/lol.npz:ro`（只读离线图标库）+ `/data`（本地持久化卷，存放 SQLite 状态库与受控样本）。
  - 网络：仅接入总控私网供 Lubic Controller 访问，对外仅允许出站访问可信配置的 VLM 上游地址。
  - **无新增存储服务**：配额计数、幂等表、详情索引均使用 Python 内置 `sqlite3` 与本地文件系统，不引入 Redis、Postgres 或外部消息队列。

---

## 4. v2 数据流、状态矩阵与资源界限

### 4.1 端到端数据流与租约生命周期

```text
[Lubic-Agent] 录制分段收尾 (PartClosed)
   │ 1. 同步登记文件租约 deadline = now + extract_timeout_sec (默认 45s)
   │    主链路上传 UPOS 并行进行，不被采集阻塞
   ▼
POST http://vodmark:8090/v2/extract  {"video_path": "/rec/...", "profile": "lol"}
   │
   ▼
[VodMark Node] (无密钥、无外呼，默认软预算 40s < Agent 45s 租约)
   │ 2. 路径校验 (allowed_dir) → 有界时长探测 (ffprobe + FLV 有界扫描)
   │    → 短片按 §7.3 的筛选策略处理，时长未知返回 failed
   │    → 粗扫 + 精修 + 裁剪 HUD → 校验 timeline 与总包体积 → 返回 VodExtraction
   │    (无论成功/降级/超时/取消，清理 /tmp 临时文件与子进程组)
   ▼
[Lubic-Agent]
   │ 3. 阶段 1 结束：立即释放原视频文件租约 (ProbeEvent::Extracted)，不阻塞删除
   │    若节点超时/HTTP 错/响应非法/超包，Agent 转为 status="failed" + 机器码
   │ 4. 阶段 2（脱离原视频）：POST /v1/vod-probe 上报总控 (总包 ≤ 768 KiB，临时错退避重试 3 次)
   ▼
[Lubic Controller]
   │ 5. 校验 part_id 归属、房间策略、每机限频、v2/v1 报文解析
   │    - skipped / failed：直接终态落库，不调中心
   │    - ready（或旧版带图）：存基础 timeline + extraction_json，入队 pending
   │ 6. 异步 Worker 认领 → POST http://vodmark-center:8091/v2/resolve (HTTP 超时 60s)
   ▼
[VodMark Center] (私网、无录播挂载、持模型凭据与 .npz 索引)
   │ 7. 校验不可信 payload → 查 part_id 幂等表
   │    → 图标库 QWER 匹配（保留原阈值）
   │    → 全命中：0 Token 直出 completed
   │    → 未命中/部分命中：仅裁剪未命中行调 VLM（检查配额）→ 可信英雄表校验
   │    → 写入脱敏详情与样本 + 触发 14 天 / 500 MiB 清理 → 返回 VodResolveResponse
   ▼
[Lubic Controller]
   │ 8. 校验响应（版本/状态/时间轴）→ 终态落库（failed 或响应非法时保留基础 timeline）
   │    投稿前等待在途解析最长宽限 15s (SUBMIT_GRACE_MS) → 跨 P 合并 → 注入简介
```

### 4.2 状态矩阵

#### 4.2.1 节点 `POST /v2/extract` 响应状态

请求体固定为 `{"video_path": "<abs_path>", "profile": "lol"}`（对齐 `lubic_proto::VodExtractRequest`）。
响应体结构为 `{"version": 2, "status": "...", "reason": "...", "timeline": [...], "payload": {...}}`（对齐 `lubic_proto::VodExtraction`）。

| `status` | 触发条件 | `timeline` | `payload` | `reason` | HTTP 状态码 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ready` | 时长可信、符合筛选策略且检测到 ≥ 1 条合法对局时间轴（含预算内软降级产出的有效基础时间轴） | 非空（1-128 条），已按 `start_sec` 升序校验 | 私有 JSON 对象（含 HUD 拼图或无图标记 + 行映射） | 可选（如降级可记 `partial_budget_degraded`，完整时省略） | `200` |
| `skipped` | 1. 可靠确认 `0 < duration < min_duration_sec` 且符合短片跳过策略；<br>2. 完整扫描确认无对局（`segments == []` 且非因预算/故障提前中止） | `[]` | 省略或 `null` | 必填：`duration_below_threshold` 或 `no_matches_detected` | `200` |
| `failed` | 1. 无法确定视频时长（`ffprobe` 与有界扫描均失败或 `<= 0`）；<br>2. 不支持的 `profile`；<br>3. 粗扫在产生任何有效时间轴前超时/熔断/解码全失败；<br>4. 路径非法、文件不存在或内部异常 | 若已产生合法基础时间轴可保留，否则 `[]` | 省略或 `null` | 必填：受限机器可读代码 | `200` |

Lubic `crates/agent/src/main.rs:373-378` 将非 2xx 统一归类为 `extract_http_error`。因此业务失败返回 HTTP 200，保留细分机器码。两个 v2 端点仅在报文畸形、超限或停机时分别用 400、413 或 503。旧端点保留原语义。

#### 4.2.2 中心 `POST /v2/resolve` 响应状态

请求体为 `{"part_id": "...", "profile": "...", "duration_sec": 90.0, "extraction": {...}}`（对齐 `lubic_proto::VodProbeRequest`）。
响应体为 `{"version": 2, "status": "...", "reason": "...", "timeline": [...]}`（对齐 `lubic_proto::VodResolveResponse`）。

| `status` | 触发条件 | `timeline` | `reason` | 总控落库与投稿行为 |
| :--- | :--- | :--- | :--- | :--- |
| `completed` | 全部保留的对局均获得通过可信校验的 `title`（图标直出或 VLM 兜底） | **必须非空**（1-128 条），所有条目 `title` 非空 | 省略 | 更新为带英雄名的时间轴 |
| `partial` | **终态**：至少 1 条对局识别出有效 `title`，且至少 1 条因低置信/VLM 502/超时/配额/幻觉被拒/非 LOL 拒识/缺 HUD 仍为 `title: null` | **必须非空**（1-128 条），已识别项保留 `title`，未识别项 `title: null` | 必填（如 `vlm_upstream_502`、`vlm_quota_exceeded`、`vlm_validation_rejected`、`partial_hud_missing`） | 更新为部分带名时间轴，正常投稿 |
| `skipped` | 合法输入无对局、无图可识别、所有有图行均为明确拒识且无识别故障，或节点已跳过 | 保留有效基础时间轴，原本无条目时为 `[]` | 必填，如 `non_lol_rejected`、`no_hud_image`、`no_matches_detected` | 若中心返回空数组，总控仍保留基础时间轴 |
| `failed` | 1. 全部条目均未获得 `title` 且发生识别故障（如 VLM 502/超时/未配置/配额耗尽/校验全拒）；<br>2. 不可信 `extraction`/`payload` 校验失败；<br>3. 不支持的 `profile` 或中心内部异常 | `[]`（总控在 `failed` 时自动保留基础 `timeline_json`） | 必填（如 `invalid_payload`、`unsupported_profile`、`vlm_upstream_502`、`vlm_timeout`、`vlm_not_configured`） | 标 `failed` 并**保留基础时间轴**，不妨碍投稿 |

### 4.3 机器可读 `reason` 规范与枚举

严格遵守 `lubic_proto::validate_vod_reason`（`crates/proto/src/lib.rs:269-283`）：长度 **1-64**，仅允许 ASCII 字母数字与 `_` / `-` / `.` / `:`，**严禁**携带异常堆栈、文件路径、URL、上游响应片段或凭据。

| 分类 | 建议 `reason` 代码 | 含义 |
| :--- | :--- | :--- |
| 节点跳过 | `duration_below_threshold`、`no_matches_detected` | 确认真实短片；完整扫描无对局 |
| 节点失败 | `duration_probe_failed`、`unsupported_profile`、`video_not_found`、`path_not_allowed`、`coarse_circuit_breaker`、`extract_budget_exhausted`、`internal_error` | 时长无法确定；不支持类型；文件不存在/越界；粗扫熔断/超预算；内部错误 |
| 节点软降级 | `partial_budget_degraded` | `status="ready"` 附带，表示预算内收敛出可用基础时间轴但部分粗扫/精修/HUD 被跳过 |
| 中心跳过 | `no_hud_image`、`non_lol_rejected`、`no_matches_detected` | 无 HUD 图像；所有有图行均拒识且无识别故障；输入空时间轴 |
| 中心部分/失败 | `vlm_upstream_502`、`vlm_upstream_error`、`vlm_timeout`、`vlm_quota_exceeded`、`vlm_not_configured`、`vlm_invalid_response`、`vlm_validation_rejected`、`partial_hud_missing`、`invalid_payload`、`unsupported_profile`、`index_unavailable`、`internal_error` | VLM 上游故障/超时/配额/未配/解析错/白名单拒识；部分局缺 HUD；载荷非法；索引不可用 |

若有已识别行，其余行均被判为非 LOL，则为 `partial/non_lol_rejected`。无命中且存在识别故障时，故障优先于无图或拒识，返回 `failed`。其余代码按用途区分。

| 范围 | 代码 |
| --- | --- |
| 无可用区间或采样覆盖不足 | `invalid_timeline`、`insufficient_coverage` |
| 中心幂等和计费 | `part_conflict`、`resolve_in_progress`、`result_expired`、`vlm_outcome_unknown` |
| 单行校验详情，对外归为 `vlm_validation_rejected` | `vlm_zh_untrusted`、`vlm_name_mismatch` |

### 4.4 实际租约、截止时间与体积界限

| 维度 | Lubic 侧硬约束（代码依据） | VodMark 侧目标预算与护栏 |
| :--- | :--- | :--- |
| **节点提取租约与超时** | Agent `extract_timeout_sec = 45s`（`pipeline.rs:88,1209-1212`），到点即释放文件租约并取消 HTTP 请求 | 节点默认总预算 **40s**（比 Agent 短 5s），其中粗扫软截止 32s、精修与 HUD 截止 35s，留 5s 给 ONNX 尾推理、JPEG 压缩与 HTTP 写回 |
| **中心解析超时与投稿宽限** | Controller `RESOLVE_TIMEOUT_SECS = 60s`（`vodmark.rs:30`）；投稿等待在途宽限 `SUBMIT_GRACE_MS = 15s`（`vodmark.rs:26`） | 中心总预算 50s，含排队、匹配、单次模型调用（默认最多 30s）与持久化。用单调时钟约束完整读写，单次 socket 超时不足以约束慢响应。投稿宽限从总控发现有在途任务时起算，可能先用基础时间轴投稿 |
| **总包体积上限** | Agent & Controller `MAX_PROBE_BYTES = MAX_BODY_BYTES = 768 KiB`（786,432 B） | 节点 `/v2/extract` 响应体硬上限 **≤ 700 KiB**（预留 68 KiB 给 Agent 外层 `VodProbeRequest` 字段与 JSON 转义）；HUD JPEG 目标 ≤ 100 KiB，解码后硬上限 **≤ 512 KiB**（对齐 `icons.py:210`） |
| **时间轴与字段界限** | `MAX_TIMELINE_ITEMS = 128`；`title` 清洗后 1-64 字符、禁控制字符及 `U+2028`/`U+2029`；`0 <= start_sec < end_sec` 且有限、按 `start_sec` 排序（`proto/src/lib.rs:263-333`） | 节点产出与中心产出前均执行同构校验函数；退化区间不补造时间，剔除并重建映射。全退化或超过 128 条返回 `failed/invalid_timeline`。两个跨 P 标志缺省为 false |

以上是默认配置。Agent 不把租约时长或体积上限传给节点。部署前核对实际值，若租约只有 30 秒，节点的 40 秒预算可能来不及回包。若总包限制已调低，Agent 仍会按自己的上限执行。节点在默认限制下也要计入封装开销。

## 5. 私有 `payload` 协议与行映射

### 5.1 私有 `payload` 结构（`payload_version: 1`）

`extraction.payload` 是仅由 VodMark 节点生成、VodMark 中心消费的 JSON 对象，Lubic 仅校验其为 JSON 对象（或 `null`）且整体不超 768 KiB，不解释其内部字段。**严禁**包含本地文件路径、凭据、模型参数或任何可执行指令。

```json
{
  "payload_version": 1,
  "extractor_version": "lol-1",
  "profile": "lol",
  "duration_sec": 3600,
  "hud_jpeg_base64": "<base64 JPEG or null>",
  "hud_timeline_indices": [0],
  "segment_meta": [
    {
      "timeline_index": 0,
      "detection_method": "clock_ocr",
      "confidence": 1.0,
      "sample_count": 16
    }
  ],
  "diagnostics": {
    "partial": false,
    "adaptive": false,
    "partial_reasons": [],
    "effective_step_sec": 120,
    "elapsed_sec": 4.12
  }
}
```

示例的 JPEG 字符串是占位符。`duration_sec` 是节点测得的媒体跨度，`extractor_version` 标识随包策略。`segment_meta` 与 `diagnostics` 可省略，出现时仅接收限定枚举、有限数和受限长度数组。诊断另含计划、尝试、成功采样数及各阶段耗时。日志使用同一套字段，补充排队时长、稀疏路径与降级原因，不记录路径或图像。节点 `failed` 和 `skipped` 的原因经 Agent 上报，中心不会收到这些请求。

### 5.2 准确行映射规则

v1 节点通常使用从 1 开始的 `segment.index` + `hud_strip_segment_indices` 对齐拼图行；v2 的 `VodTimelineItem` 移除了 `index` 字段，因此必须通过显式索引消除位置歧义：

1. **v2 映射（0-based）**。裁剪时先统一行宽高，再拼接和压缩，避免中途分辨率变化导致切行错位。
   - `hud_timeline_indices` 为严格递增、无重复的整数数组，长度 `M` 等于 `hud_jpeg_base64` 纵向拼图的等高行数（`1 <= M <= 12`，受 `icons.py` 行数上限约束；若 `timeline` 条目超过 12，节点最多抽取前 12 条有效 HUD 行并记录对应下标，其余条目中心保留 `title: null`）。
   - 第 `k` 行（0-based，`0 <= k < M`，对应图标/VLM 的 1-based 行号 `k + 1`）精确映射到 `timeline[hud_timeline_indices[k]]`。
   - 校验不变量：
     - `hud_jpeg_base64` 非空 ⇔ `hud_timeline_indices` 非空；
     - 每个 `idx in hud_timeline_indices` 必须满足 `0 <= idx < len(timeline)` 且互不重复。
2. **混合命中二次裁剪映射**：
   - 假设输入 `M = 3` 行，对应 `hud_timeline_indices = [0, 1, 3]`（其中 `timeline[2]` 本身无 HUD）。
   - 图标库命中第 1 行（`timeline[0]`）和第 3 行（`timeline[3]`），未命中第 2 行（`timeline[1]`）。
   - 中心仅将第 2 行裁剪成新的 1 行 JPEG 发给 VLM，维护局部映射表 `vlm_row_to_timeline_idx = [1]`。
   - VLM 返回 `index: 1`（1-based）时，通过 `vlm_row_to_timeline_idx[1 - 1]` 精准回填到 `timeline[1]`，绝不污染 `timeline[0]` 或 `timeline[3]`。
3. **时间轴和英雄名分开判断**。Lubic `crates/controller/src/main.rs:3093-3104` 收到 `failed` 或空时间轴时会使用基础时间轴。旧 CLI 的 `backfill_champions` 按 `is_lol=false` 删除并重排段落，若原样用于 v2，部分拒识会删除段落，全部拒识又会被总控恢复。冻结契约没有清空基础时间轴的信号。节点需要在输出基础时间轴前完成目标对局筛选，不能依赖中心清空。对已进入时间轴的段，单次模型拒识不能推翻跨帧观测，拒识行不填标题，不影响其他行。旧 CLI 行为保持兼容。

### 5.3 节点响应体积守卫

节点在序列化 `/v2/extract` 响应前计算 UTF-8 字节长度：
- 正常目标：HUD JPEG ≤ 100 KiB（base64 约 134 KiB），完整 JSON < 150 KiB。
- 若 JPEG 超过 512 KiB 或序列化响应超过 **700 KiB**：先降低 HUD JPEG 质量/宽度重试（底线宽度 480px，质量 45），仍超限时剥离 `diagnostics` 与 `segment_meta`；重测 JPEG 与响应两项硬上限，仍超限则放弃携带 `hud_jpeg_base64`（置 `null`、`hud_timeline_indices: []`），优先保住基础 `timeline` 可达总控，避免触发 Agent `probe_payload_too_large`。

---

## 6. 滚动兼容设计（双旧 HTTP、全 CLI 与旧队列）

### 6.1 保留的两个旧 HTTP 接口

1. **节点 `POST /v1/extract`**（及 `GET /health`）：
   - 与 `POST /v2/extract` 共用同一 `VodmarkHTTPServer` 实例、同一并发信号量与同一预热 `RapidClockOCR` 实例。
   - 保留原有 HTTP 错误码语义，未知时长走探测错误。保持现有请求参数与响应 Schema（`schema_version: "1.0"`）完全不变，供未升级的旧 Agent 或独立脚本继续调用。
2. **中心 `POST /v1/identify`**（及新增 `GET /health`）：
   - 与 `POST /v2/resolve` 共用同一多线程 `CenterHTTPServer` 与同一只读 `Index` 实例，同时修复原 `icons.py:224` 单线程 `HTTPServer`、缺 `/health`、无优雅停机的债务。
   - 该接口只做本地图标匹配，不调用模型或扣额。保持 `POST /v1/identify` 原始二进制 JPEG + `X-Hud-Rows` 请求头与 JSON 响应格式完全不变。

### 6.2 保留全部 CLI 子命令

- `vodmark analyze`、`vodmark extract`、`vodmark identify`、`vodmark serve` 四个子命令参数与退出码（含超时 `124`）保持完全兼容。
- `python -m vodmark.icons build <version> <out.npz>` 与 `python -m vodmark.icons serve <index.npz>` 保持兼容。
- 新增中心子命令：`vodmark center`（支持 `--host`、`--port`、`--index`、`--data-dir`、`--config` 等参数），与 `vodmark serve` 共享同一镜像。

### 6.3 中心 `/v2/resolve` 三种 `extraction` 输入兼容

外层始终使用 `profile`，有 `version` 只走 v2，拒绝未知版本或混用。旧格式校验内层 `game` 与外层一致，若有内层 `part_id` 也须一致。录制时长与节点测量值独立，不能用外层 0 截断已有时间轴。

| 输入形态 | 判定特征 | 时间轴提取与行映射方式 | 备注 |
| :--- | :--- | :--- | :--- |
| **形态 A：v2 `VodExtraction`** | `extraction.version == 2` | 读取 `extraction.timeline` + `extraction.payload`（`payload_version: 1`），用 0-based `hud_timeline_indices` 映射 | 若为 `skipped`/`failed`，校验后映射对应终态，不调 VLM。空对象或缺失材料按无图处理 |
| **形态 B：旧 `/v1/extract` JSON** | `extraction.schema_version == "1.0"` 且含 `segments`（无 `version: 2`） | 将 `segments` 按 `start_sec` 排序转为 `VodTimelineItem`；用 `hud_strip_segment_indices`（引用唯一的原始整数 ID，不假设连续或等于数组序号）通过 `seg.index -> timeline_idx` 映射表对齐 `hud_jpeg_base64` | 忽略 `champion`/`champion_en`，旧 `skipped` 只映射可信原因码。旧版时长 0 且无样本返回 `failed`，不推断短片 |
| **形态 C：旧 Agent 1.0 上报 / 旧队列重建对象** | 与形态 B 结构一致（由 Lubic `parse_legacy_v1_probe` 或 `reconstruct_legacy_extraction` 生成） | 同形态 B；若 `hud_strip_segment_indices` 缺失但 `hud_jpeg_base64` 存在，拒绝而非猜测（防止错位） | **历史记录 `duration_sec == 0` 兼容**：中心不因顶层 `req.duration_sec == 0` 拒绝已有有效 `segments` 与 `hud_jpeg_base64` 的旧队列样本 |

---

## 7. 节点采集可靠性专项设计

### 7.1 3600.35s / 7.57GB FLV 探测为 0 事故评估与修复

事故原件已删除，无法确认唯一根因。

#### 基线复现实验

在 `bd14717` 上，隔离环境的 67 项现有测试通过。另用临时目录和模拟返回检查了两条尚未拦截的路径。

- 本机 ffprobe 9.0.1。用 FFmpeg 生成 64×64、1 fps、3601 帧的 AVC FLV，将 AMF `duration` 写为双精度 0，将末时刻移到 3,600,350 ms，分别给视频标签加 0 和 7,365,449 ms 的起点偏移。完整文件分别报告 3600.350 和 10965.799 秒，`probe_duration` 都得到 3600。各自删末字节、追加 `0x01` 或把末尾四字节置零后，6 例均报告 0，`extract_local_video` 均给出 `duration_below_threshold`。小文件验证了故障路径，不能代表大文件耗时。
- 用内存替身拦截 `urllib.request.urlopen`，只注入一行结果。现有 `identify_lol_champions` 和 `backfill_champions` 将“苦难同行者”和 `Sylas` 一起写入目标段。此检查只验证校验缺口。后续把 502 与错误名称作为独立用例，不重发模型请求。

#### 时长探测和恢复

1. 先记录 ffprobe 的 `start_time` 和 `duration`，在取整前检查数值是否有限且为正。`ffmpeg.py` 现有校正只在 `0 < start < reported` 时检查最后一个标签。损坏的回链或末尾脚本标签会让这条路径失效。遇到 FLV，将探针与下述独立证据交叉核对，不依赖 Lubic 时长。
2. 头尾各读至多 8 MiB，额外扫描合计不超过 16 MiB，受同一截止时间和取消信号约束。校验 FLV 头与 DataOffset，排除脚本、配置、结束标志和无有效负载的标签。首尾按同一媒体轨比较 DTS，抽帧仍按实际 PTS 定位。
3. 先沿 `PreviousTagSize` 逆查最多 8 个标签。若回链异常，在尾窗内找自洽标签链。核对类型 8 或 9、StreamID 为 0、负载尺寸与边界、回链长度等于负载加 11、相邻标签连续。拒绝孤立伪签名。末标签仅回链损坏时，用前方连续链、完整负载与文件边界佐证，允许尾部 ±1 字节。负载被截断时退至上一完整媒体标签。
4. 拼合高 8 位和低 24 位。取 `span_sec = (last_ts_ms - first_ts_ms) / 1000`，拒绝回绕、明显时钟重置和不可信跨度。若探针报的是绝对终点，采用可信跨度，已报相对跨度则不重复扣减。探针为 0、N/A 或失败而扫描可信时恢复并记录 `duration_recovered_from=flv_bounded_scan`。无异常证据的正常探针继续可用。发生不可解释的冲突、扫描不足以确认异常值或临近短片门槛且证据不足时，返回 `failed/duration_probe_failed`。
5. 仅可靠的正时长低于门槛才是短片。回归要求上述 6 个可恢复样例都恢复至 3600.35 秒附近（精度按标签间隔验证），不能以全改成失败通过。另测尾部脚本标签、伪签名、损坏无解、回绕、正常短片、非 FLV 与绝对时钟对照。

### 7.2 一小时录播的粗采样超时与预算

#### 现状与瓶颈分析

优先复用以下三项能力。
- 自适应粗扫（`local.py:323-346`：首尾优先采样，每批按实测解码 + OCR 耗时重算剩余可负担步长）；
- `SparseFLV` 稀疏随机访问（`flv.py`：≥ 512 MiB AVC FLV 每次最多读 2×8 MiB 窗口写单帧临时 FLV 解码）；
- 预算预留（`local.py:441-443`：`reserve = min(8.0, total * 0.2)`）。

1 小时录播按 120 秒间隔约需 30 个粗采样点。32 秒粗扫预算还要扣掉排队、探测、锁等待和 OCR，用满步长的余量很小。现有模拟测试已覆盖扩步和保留观测，实际瓶颈需按阶段耗时、稀疏路径命中和资源数据定位。

1. **记录稀疏读取与回退**
   - 在 `extract_summary` 诊断日志中记录 `sparse_flv: true/false` 及 `sparse_fallback_reason`（如 `not_flv`、`below_min_size`、`no_avc_header`、`no_first_keyframe`、`invalid_header`），便于排查为何落入慢速 `ffmpeg -ss`。
   - 对 `SparseFLV.open`：修复 0 时长后确保有效 `duration` 传入；检查 8 MiB 头部窗口是否足以覆盖大码率 FLV 首关键帧（保持有界，避免无界读盘）。
2. **在截止前保存可用观测**
   - 现状问题：`server.py:302` 在 `elapsed >= timeout_sec` 时即便 `extract_local_video` 已经收敛出部分 `segments` 也直接返回 `504`，导致 Agent 转成 `failed` 并丢失全部基础时间轴。
   - v2 改造：节点默认总预算设为 **40s**（低于 Agent 45s 硬租约）：
     - `T = 0-32s` 包含请求体、排队、探测和粗扫阶段（`scan_deadline`），动态扩步长；到点保留已完成观测并进入聚类；
     - `T = 32-35s`：精修与 HUD 抽取截止（`finish_deadline`），优先复用粗扫已缓存的 `coarse_in_game_frames`（0 额外 ffmpeg 调用）；
     - `T = 35-40s`：仅允许在途单次 OCR 收尾、拼图压缩与 JSON 序列化。
     - **收敛规则**：只要在返回前已产出 ≥ 1 条合法 `timeline`（哪怕未精修或部分局缺 HUD），`/v2/extract` 返回 `status: "ready"`（可附 `reason: "partial_budget_degraded"`），绝不因触发软预算而返回 `504` 丢弃结果；仅当 0 观测/0 有效时间轴且预算耗尽时返回 `status: "failed", reason: "extract_budget_exhausted"`。
3. **并发与资源控制**
   - 以 1-2 vCPU 为初始测试规格，节点部署推荐 `--max-concurrency 1 --workers 2`（允许通过 CLI 调大），避免多请求争抢 `RapidClockOCR._lock` 与磁盘顺序读带宽导致双双超时。
   - 队列等待时间计入单次 40s 总预算；若排队后剩余预算不足最低可行阈值（如 `< 5s`），快速返回 `status: "failed", reason: "extract_budget_exhausted"`，尽早释放 Agent 租约。
4. **临时文件与子进程清理**
   - 维持 `tempfile.TemporaryDirectory` 作用域，确保所有单帧 `.flv`/`.jpg` 临时文件在 `finally` 中回收；
   - 单请求超时或检测到断连后，停止该请求新任务，只终止和回收归属于该请求的进程组。全局 `terminate_active_subprocesses()` 仅用于服务停机。覆盖取消与注册竞态、等待退出、异常释放并发槽和另一并发请求不受影响。
   - ONNX 推理一旦进入原生调用无法靠线程超时中断。限制并发和锁等待，预留尾部时间，记录超预算次数。40 秒是工作预算，硬租约由 Agent 独立执行。节点不能依赖客户端超时自动中断工作。

### 7.3 混播与跨 P 边界

时间轴回答“主播在哪段时间玩了哪个英雄”。按对局输出相对本分 P 的起止秒数，英雄未确认时保留区间并令 `title=null`。两局之间允许有空档，不把上一局延伸到下一局起点。排队、其他游戏、观看视频和观战尽量排除在对局之外，也不能据此跳过整段录播。

- **逐段判断**。在基线上用合成观测验证过，连续三个时钟读数即使全无玩家 HUD 仍可形成一局。一旦时钟聚类非空，现有全局 HUD 兜底又会漏掉其他时钟被遮挡的局。v2 逐候选区间核对多帧的时钟进度与玩家 HUD，在未覆盖区间检查持续的玩家 HUD。单一画面、单一时钟或颜色命中不足以认定本人在玩。记录排除理由，不能因一处插播清空其他对局。
- **边界精修**。二分时检查时钟是否仍属同一局，不能只看能否读出时间。利用最后的同局观测、其后的明确离局或重置证据限定搜索范围。时钟重置后即使英雄相同也分局。预算不足保留已确认区间，标记降级。若没有有效区间，且采样失败或实际观测空洞足以漏掉目标对局，返回 `failed/insufficient_coverage`，避免误报整段无对局。用实际采样间隔和最少有效观测数判覆盖，不能仅凭自适应开关判断。
- **首尾续局**。仅首条和末条分别有资格标记来自上一 P、延续至下一 P。以实际首尾帧、连续时钟反推的起点、玩家 HUD 和有无明确离局为依据。开头游戏时钟接近 0 的新局不能仅因位置靠前就标为续局，尾部离边界近也不能单独证明延续。确认越界的区间裁到 0 或本 P 可信时长。跨多个 P 的中间段可同时置两标志。不得读取相邻文件或依赖 Lubic 提供上一 P 结果。
- **可验证的局限**。全屏播放玩家视角录像可能与本人操作具有相同画面。若没有播放器边框、进度跳变、回放或观战界面等可区分证据，无法保证辨别身份。用真实混播样本分别评估误收与漏局。模型只看到 HUD 裁片，不能据此认定整局来源。

**短尾策略（已定）**。现有 600 秒门槛会让 240 秒的续局分 P 在抽帧前直接跳过，无法还原终点。`video_path` 和 `profile` 不携带上一 P 状态。v2 对可靠时长低于门槛的短片先在原预算内做有界首尾采样：取开头相邻采样和尾段样本，以多帧同局进度与玩家 HUD 判断续局，不用一张截图猜测。有可靠续局证据时保留区间并置对应延续标志，否则仍返回 `skipped/duration_below_threshold`。未知时长不能触发短片跳过。仅 v2 生效，旧 CLI 与 v1 沿用原门槛。

示例中 P1 的媒体时长为 3600 秒。两局之间的 540 秒为未标注空档。

| 分 P | 区间（秒） | title | 来自上一 P | 继续至下一 P |
| --- | --- | --- | --- | --- |
| P1 | 300–1740 | 塞拉斯 | false | false |
| P1 | 2280–3600 | 杰斯 | false | true |
| P2 | 0–660 | 杰斯 | true | false |

验收还要覆盖 P2 开头恰好新开一局、跨三 P、短尾、缺 P、仅一侧有标题和两侧标题冲突。VodMark 交付每 P 区间与标志，跨 P 合并、章节、简介和评论区跳转均由 Lubic 决定。Lubic `1de2909` 的 `merge_parts` 在前 P 标记延续时还会把下一 P 前 15 秒内开始的首条当续局，且 `MergedToPart` 仅存末 P 编号。联调须验证误合并并提示展示侧保留末 P 的 `end_sec`。冻结响应已包含该秒数。

## 8. 中心识别管线与质量容错设计

### 8.1 保留图标库阈值 + 高置信直出 + 仅送未命中行

严格保留 `src/vodmark/icons.py:154-158` 现有阈值，在足够标注数据支持前保持不变：
- `best[first] >= 0.78`（4 槽去最低后 best-three 均值 ≥ 0.78）
- `best[first] - best[second] >= 0.12`（第一名领先第二名 ≥ 0.12）
- `(slots[first] >= 0.68).sum() >= 3`（至少 3 个技能槽相似度 ≥ 0.68）

执行流程：
1. 若输入包含有效 `hud_jpeg_base64` 与行映射 `M` 行：调用 `icons.identify(index, jpeg_bytes, M)`。
2. **全命中（`remaining == []`）** 全部行直接采用 `index.names` 中文名；若全部 `timeline` 条目均已覆盖，**0 Token** 直出 `status: "completed"`；若有部分 `timeline` 条目本身无 HUD 行，返回 `status: "partial", reason: "partial_hud_missing"`。
3. **部分命中（`games` 非空且 `remaining` 非空）** **仅将 `remaining` 对应的未命中行**按序裁剪拼成新 JPEG（复用 `icons.py:191-199` 逻辑，注意保持原始像素宽与高质量 JPEG 92 避免二次压缩糊化），送入 VLM。
4. **全部未命中（`games == []`）** 按原行序重编码纯像素，剥离 EXIF、注释和尾随数据，再交给 VLM。

### 8.2 `partial` 终态与「Jayce 约 0.69 → 502」场景处置

根据杰斯事故构造混合样例。假设同一分 P 有 2 局，第 1 局图标库高置信命中（测试索引中 `Sylas` 对应「塞拉斯」，假设得分 0.86 且其余条件均通过），第 2 局为 Jayce（图标得分约 0.69，未达 0.78 阈值）进入 VLM 兜底，此时上游返回 HTTP 502：

1. **禁止整片回滚**：第 1 局的图标库命中结果**必须保留**，不得因第 2 局的 VLM 502 将整片标为 `failed` 而丢弃第 1 局英雄名。
2. **终态返回 `partial`**：
   - 第 1 局：`title: "塞拉斯"`；
   - 第 2 局：`title: null`；
   - 响应：`{"version": 2, "status": "partial", "reason": "vlm_upstream_502", "timeline": [...]}`。
3. **全未命中且 502 场景** 若该分 P 没有任何行被图标库命中且 VLM 返回 502，中心返回 `{"version": 2, "status": "failed", "reason": "vlm_upstream_502", "timeline": []}`，Lubic 自动保留基础时间轴并记录失败原因。
4. **同一分 P 不重发**。遇到 502 立即按上述规则结案。后续重复请求只查持久记录，详见 §9.3。

### 8.3 可信名称与 ID 校验

中心启动时加载 §2 的版本化索引。以 Riot ID 和简中显示名建立双向映射，拒绝重复或歧义项。首版只去除首尾空白，对 ID 做 ASCII 大小写归一。若需兼容别名，须先用标注数据审核并随版本发布。禁止凭低分候选推测未知别名。

- 模型必须返回单一 JSON 对象，`games` 中每行含真正的整数 `index`（1 到未命中行数）、布尔 `is_lol`。缺失行留空，越界行丢弃，重复行号整组拒绝。禁止从任意散文中捞取对象、将字符串强转为布尔或覆盖图标命中。
- 正向识别要求 `champion_en` 与 `champion_zh` 都是非空合法字符串，分别命中同一条记录。以 ID 为主键，中文字段用于一致性校验。输出只取索引的规范中文名。拒绝控制字符、超长文本、未知 ID、未知中文名和矛盾配对。`Sylas` 与「苦难同行者」记为 `vlm_zh_untrusted`，`Sylas` 与「杰斯」记为 `vlm_name_mismatch`。`is_lol=false` 走 §5.2 的拒识规则。
- 留存匹配器每行返回的前五位候选和四槽分数，低分候选不写入 Prompt。合法但看错英雄的配对仍能通过词表校验，比如真实为杰斯而返回塞拉斯与 `Sylas`，需要阶段 3 的标注回归来度量。

### 8.4 旧 Prompt 与模型调用迁移评估

旧 Lubic 的 `main.rs::vodmark_step` 已体现先匹配、再映射剩余行、占额、调用模型、保存详情的顺序。中心直接调用本包匹配器，省去内部 HTTP。沿用已有 Python 客户端的消息构造、图像编码和用量处理，隔离旧 CLI 的宽松解析与删除逻辑。

| 维度 | Lubic 旧实现 (`4513577:crates/controller/src/vodmark.rs`) | VodMark 旧实现 (`src/vodmark/vlm.py`) | VodMark 中心 v2 统一方案 |
| :--- | :--- | :--- | :--- |
| **HTTP 安全** | 禁用重定向（`Policy::none()`）；上游错误正文不透出，仅返回 `HTTP <status>` | `urllib.request.urlopen` 默认跟随重定向；`HTTPError` 回显前 300 字节正文 | 新建自定义 `NoRedirectHandler` 禁用重定向；校验 `base_url` 仅 `http`/`https` 无 userinfo/query/fragment；错误与日志**绝不透出**上游正文与凭据 |
| **模型参数** | 支持 `reasoning_effort`（`none`/`minimal`/`low`/`medium`/`high`/`xhigh`）、`temperature: 0.0`、`max_tokens: 512` | 无 `reasoning_effort` | 迁移支持可选 `reasoning_effort`、可配 `model`/`timeout_sec`；保持 `temperature: 0.0` |
| **Prompt 能力** | 无 `is_lol` 拒识字段 | 含 `is_lol` 拒识（排除非 LOL 游戏/桌面/OB 视角） | 保留 `is_lol` 拒识。要求 `champion_en` 为 Riot 官方 ID，`champion_zh` 为同一 ID 在已核验 Data Dragon 版本中的规范简中显示名。禁止简称、称号和臆造名称，不确定时留空 |
| **输出解析与清洗** | 剥离 Markdown 代码块 + `sanitize_champion`（禁控制字符/U+2028/U+2029，32 字截断） | `_extract_json_payload` 非贪婪 `raw_decode` 扫描 | 仅兼容完整 JSON 和单层完整代码围栏，按 §8.3 做严格结构、类型和词表校验 |

---

## 9. 安全、配额、幂等与留存

### 9.1 不可信 `payload` 校验清单

节点 v2 限制请求体 64 KiB、只接收 `video_path` 和 `profile`。文件访问限定在只读录播根目录，解析符号链接后校验普通文件，防止替换竞态。限制 FFmpeg 和 ffprobe 的输入协议与容器，拒绝播放列表、间接引用和网络读取。未设置允许根时不开放 v2 文件读取，保持旧接口使用方式。请求体读取设截止时间，限制连接和在途任务总数。

中心将 `POST /v2/resolve` 收到的 `extraction` 及其 `payload` 视为**不可信输入**，入口即执行：

1. **体积与解析上限**：请求体硬上限 **768 KiB**（超限返 `413`）；UTF-8 解码与 JSON 解析失败返 `400`，语义校验失败为 `failed/invalid_payload`。
2. **禁止危险行为**：绝不把输入中的任何字符串当作本地文件路径读取；绝不向输入中的任何 URL 发请求；绝不从输入读取 `model`/`base_url`/`api_key`/`prompt` 等模型参数或执行其中的指令。
3. **字段与时间轴校验**：拒绝重复 JSON 键、非有限数、过深嵌套、布尔冒充数字及未知私有格式。校验 `part_id`、`profile` 非空且受限长度，内外 profile 必须一致。不采信输入标题或模型指令；`duration_sec` 有限且 `>= 0`；校验 `timeline` 满足 ≤ 128 条、`0 <= start_sec < end_sec`、有序、单行 `title` ≤ 64 字符无控制字符。
4. **图像安全校验**：
   - `hud_jpeg_base64` 仅允许标准 base64，解码后硬上限 **≤ 512 KiB**，必须以 JPEG magic `FF D8 FF` 开头；
   - 复用 `icons.py:174-178` 尺寸与解压炸弹防护：`Image.open(..., formats=["JPEG"])`，校验 `w <= 2048`、`w * h <= 6_000_000`、单行高宽比 `0.12 <= (h / count) / w <= 0.65`，捕获 `Image.DecompressionBombError`。
   - 带图时校验行数为 1-12、索引有效且唯一。无图对应空映射。完全解码后按行重编码，图片中的文字不能修改提示词或触发工具。
5. **模型输出**。限制响应体至 256 KiB，拒绝重定向和异常编码。模型只接收固定 Prompt、行数和未命中 HUD 的像素，不接收标识、路径、额外元数据或任意文本。

### 9.2 模型凭据与脱敏

- 凭据仅存于中心独立配置/环境变量；启动时校验 `base_url` 格式（对齐旧 Lubic `VlmConfig::validate`）。
- 脱敏边界：
  - HTTP 响应：仅返回契约字段（`version`/`status`/`reason`/`timeline`），绝不返回上游错误正文、模型配置、密钥或本机路径。
  - 日志与留存库：不记录 `Authorization` 头、API Key、视频本地路径；VLM 上游 HTTP 错误仅记录状态码与归一化错误码，不落盘原始上游错误体。

### 9.3 请求去重与每日配额

中心单实例独占持久目录，用 Python `sqlite3` 唯一键和短写事务串行化认领、占额和清理，网络等待在事务外。以本地卷为故障恢复边界。以下策略适用于 `/v2/resolve`，含三种材料格式。

1. 先校验再认领。用去首尾空白的 `part_id` 计算 SHA-256 摘要作为唯一键，日期、profile 和算法版本均不参与分键。短期内保存规范化请求指纹，同键不同材料返回 `failed/part_conflict`，不改首份记录。并发同请求共享首份计算，等至首请求的截止点并给持久化预留时间。优先由认领者在截止前固化已确认结果并唤醒等待者。只有无法读到终态且本请求也耗尽预算时才返回 `failed/resolve_in_progress`，不影响原任务。总控将该失败视为终态，可能只使用基础时间轴，不能假设它会重试。已有终态（包括失败）直接重放。
2. 认领者执行图标匹配。只在有未命中行且模型已启用时尝试预占。按中心可信时区的自然日统计请求数，初值沿用旧总控默认 UTC+08:00、每日 500 次，0 表示禁用。用一个事务校验额度、递增计数、保存已确认结果和 `dispatch_reserved` 状态。持久提交成功后才允许唯一一次发送。禁用、配额耗尽、存储异常均不发送。无命中返回 `failed`，有命中保留 `partial`。
3. 禁止自动重试。502、超时、断连、响应无效均不退额、不重发。用量缺失记未知。重启后仅未占额的未完成任务可再次做本地计算。已占额无终态的请求从已保存结果结案，记 `vlm_outcome_unknown`，有命中返回 `partial`，无命中返回 `failed`。这覆盖提交后尚未发出就崩溃的窗口，宁可少识别一次。终态与用量一次提交，回包中断仍可重放。
4. 清理时原子删除详情、请求指纹、终态和样本，长期只留不可逆键摘要。仅剩摘要返回 `failed/result_expired`，永不再次识别或扣额。长期标记和按日汇总计数与短期内容分开核算，前者随唯一分 P 数增长。升级和回滚必须复用该卷，丢失或恢复旧快照会破坏保证。状态异常时暂停模型调用，不能自动重建空库继续计费。

### 9.4 识别详情与样本

- 固定保留至多 14 天、合计最多 500 MiB（524,288,000 B），无需开关。短期详情与对应 HUD JPEG 一起存 SQLite，避免用外部标识拼文件名。数据目录仅服务用户可访问。禁止保留完整录像、路径、模型密钥、HTTP 头或未过滤的响应正文。
- 每次记录键摘要、采集与识别算法版本、索引、Prompt 版本、模型标识、分段与行映射、各候选及槽分、未命中行、模型结构化返回的受限字段和拒绝原因、最终结果、计时、请求数和 token 用量。异常返回只记分类、长度和摘要。只保留去元数据的 HUD。节点未上送中心的失败只能通过节点脱敏日志和 Lubic 终态追踪，不新增链路。
- 按序列化详情、结果和 JPEG 的实际字节统一计量，含在途预留。写前事务内先清到期记录，再按最早创建时间淘汰已完成记录，空间不足时拒绝新占额。启动、读写及空闲定时清理，过期不得重放。开启安全删除，限制日志增长并回收空闲页。数据库页、事务日志和长期标记需另计磁盘开销，500 MiB 是识别内容上限。

## 10. 分阶段实施计划

以下各步均在 VodMark 内进行，写入范围含对应的 `tests/`。每步开始冻结具体文件与验收命令，修 bug 先看到复现检查失败。涉及 HTTP、子进程或并发时当步启用 Tier 2，独立审查收敛后再验收和本地提交。

| 阶段 | 修改范围 | 验收与主要风险 |
| --- | --- | --- |
| 1A 时长 | `ffmpeg.py`、`sources/flv.py`、`sources/local.py` | §7.1 可恢复样例必须恢复，未知明确失败。验证扫描上界、伪标签、绝对时间、短片和非 FLV 对照 |
| 1B 采集预算 | `sources/local.py`、`ffmpeg.py`、`models.py`、必要的 OCR 与裁剪代码 | 40 秒模拟时钟和真实子进程验证降级、并发取消、停机回收。无有效观测不得报短片 |
| 1C 混播与续局 | `games/lol.py`、`sources/local.py`、`models.py` | §7.3 逐局判断、等待空档、时钟重置、跨 P 首尾与缺失证据，旧 CLI 行为对照 |
| 1D 节点接口 | `contract.py`、`server.py`、`cli.py` 和 LOL 策略 | §4-6 新旧接口共存，验证体积、路径、无外呼、诊断与行映射，保留 CLI |
| 2A 中心纯逻辑 | `contract.py`、`icons.py`、LOL 校验与融合模块 | 三种输入、索引版本、阈值边界、行错位及幻觉回归。无网络 |
| 2B 状态 | `store.py` | 用临时库和可控时钟验证并发同键、不同键争最后一额、跨日重放、崩溃窗口、过期、容量、磁盘错误与重启 |
| 2C 中心接入 | `center.py`、`vlm.py`、`cli.py`，按依赖核查结果调整包声明和镜像 | 接通 `/v2/resolve`、`/v1/identify` 与模拟模型，先有 2B 再允许发请求。验证禁用、502、超时、重定向、脱敏、跨进程重放及并发清理 |
| 3A 独立回归 | `tests/` 和合成样本生成工具 | 隔离运行两个服务与模拟上游，覆盖 v1/v2、新旧混跑、恶意输入、慢请求、进程退出和资源回收 |
| 3B 评测 | 离线评测工具、标注格式与测试 | 按 §11.2 固定数据集分组、口径和版本。缺真实样本只报告缺口，合成结果不能代表生产 |
| 4 交付 | `README.md`、`docs/`、配置与联调示例 | 双角色启动、升级回滚、样本生成和本地模拟命令可复现。交给 Lubic 会话做跨项目联调与最终集成验收 |

## 11. 测试验证体系、离线评测与升级回滚

### 11.1 先红后绿（TDD）与 Tier 2 隔离集成测试

1. **先红后绿必测清单**：
   - FLV 探测 0 回归：构造 `ffprobe` 返回 `0` / 尾 ±1 字节 / 损坏 `PreviousTagSize` / 末尾 `type=18` script tag / 绝对时间戳 FLV 样本，先验证旧实现失败（误判 `skipped` 或算错时长），再修至通过。
   - 预算降级：模拟慢帧解码触发 40s 软截止，验证返回 `200 + ready` 保留基础时间轴而非 `504`。
   - 混合识别与容错：先用测试索引确认 `Sylas` 与「塞拉斯」可正常接收，未审核简称、错误中文名和矛盾配对均不得放行。构造 2 行拼图（1 行高置信命中 + 1 行 0.69 未命中），Mock VLM 返回 `502` / 超时 / 幻觉名「苦难同行者」，验证返回 `partial`、不丢已命中行、不放行幻觉名。
   - 安全防线：不可信 `payload` 携带本地路径、`http://127.0.0.1` URL、模型参数覆盖、超 768 KiB 包、伪造 JPEG magic、越界 `hud_timeline_indices`，全部拦截。
2. **Tier 2 隔离集成测试规范**
   - **隔离环境**：使用 `port = 0` 绑定本机临时端口、`tmp_path` 临时目录、内置 `HTTPServer` 模拟 OpenAI VLM 上游（可控返回 200 / 502 / 延迟 / 幻觉 JSON / 重定向 302）。
   - **隔离凭据与网络**：测试全程禁止访问公网、禁止读取宿主机真实录播与真实 API Key。
   - **完整链路覆盖**：测试进程同时拉起本地 Node 服务 + 本地 Center 服务 + Mock VLM，驱动完整 `POST /v2/extract` → 封装 `VodProbeRequest` → `POST /v2/resolve`（并覆盖旧 `/v1/extract` → `/v2/resolve` 与 `/v1/identify` 兼容路径）。

   - **故障注入**。在占额提交前、提交后发送前、服务端收到请求后、写回前强制退出，再用同一数据目录重启。断言同键总发送次数与扣额次数均不超过 1，已确认结果可恢复。对照测试无关分 P 不受取消影响，临时端口、进程树、文件与并发槽全部释放。

### 11.2 真实样本评测

阶段 3 使用获准的离线样本清单，记录匿名分组 ID、媒体摘要、分 P 时长、标注区间、两端延续标志、英雄 ID 或非 LOL 标签、HUD 行号和质量分组。另标注本人游戏、排队、其他游戏、观看录像、赛事观战和画面遮挡。独立报告混播中误收的非目标段数、漏掉的真实对局数和整段误跳过率。相邻分 P 和同一场录播放入同一组，调参和留出集分离，固定版本、硬件限制、算法、索引、Prompt、模型和随机种子。真实材料不入库到 Git，中心留存不自动转为长期数据集。只有 HUD 时只评价识别，不推算采集质量。

| 层面 | 口径 |
| --- | --- |
| 采集定位 | 预测段与真值按时间 IoU ≥ 0.8 一对一最大匹配，报告精确率、召回率、F1、匹配段首尾 MAE 和跨 P 标志准确率 |
| 性能与可靠性 | 按请求统计各状态占比、软降级率、无响应或失败率、租约超时率。分阶段报告墙钟 P50/P95、CPU 秒、峰值 RSS、读取字节与临时空间，单列 1 小时大文件、并发和冷启动 |
| 图标 | 直出率为直出行数除以有效 HUD 行数，直出准确率为其中正确行占比。另报无图段占比与非 LOL 误报数 |
| VLM | 实际发起调用的唯一分 P 数除以有效识别分 P 数，另报送模行占比、拒识率、调用错误率、已知 token 用量及用量缺失数。模拟和录制回放单列，不能推算线上效果或费用 |
| 终态 | 有名行的正确率和全部标注对局的正确识别率分列，后者将漏局和空名计入分母。按唯一分 P 统计四终态及传输错误，单列各失败原因 |

每项附计数，分母为零标为不可评估。无真实样本时交付可重复的合成演练与缺口清单，不发布真实准确率结论。

### 11.3 滚动升级、回滚与隔离联调清单

严格对齐 Lubic `docs/design/vodmark-v2.md` 上线顺序：

1. **升级顺序**：
   - **Step 1（VodMark 中心）**：准备中心配置、独立 VLM 凭据、日配额、只读 `.npz` 索引与 `--data-dir` 卷；部署新中心容器，验证 `GET /health`、旧 `POST /v1/identify` 与新 `POST /v2/resolve`（含旧报文兼容）。
   - **Step 2（VodMark 节点）**：升级边缘节点容器，验证 `GET /health`、旧 `POST /v1/extract`（服务未升级的旧 Agent）与新 `POST /v2/extract`。
   - **Step 3（Lubic 总控）**：切换 `vodmark_local_url` 指向新中心（不破坏性删除旧模型设置与历史留存），验证旧队列排空或兼容恢复、新旧 Agent 混跑正常。
   - **Step 4（Lubic Agent）**：灰度升级 Agent 切换至 `POST /v2/extract`。
2. **回滚顺序（严格相反）**：
   - 先回滚 Agent → 再回滚总控 → 再回滚 VodMark 节点 → 最后回滚 VodMark 中心。总控回退前需先排空 v2 队列，确认旧版可读取所需的历史数据与设置，避免对已占额任务重复触发旧模型。不得自动迁移密钥、删除旧配置或覆盖中心的幂等卷。
3. **供 Lubic 会话使用的隔离联调清单**。完成前不安排生产切换。
   - [ ] 新节点 + 新中心 + 新总控 + 新 Agent 全链路跑通（含 `completed`、`partial`、`skipped`、`failed` 四终态）。
   - [ ] 新总控 + 旧 Agent 1.0 报文、以及旧队列 `extraction_json IS NULL`（含 `duration_sec == 0`）经新中心 `/v2/resolve` 兼容通过。
   - [ ] 新节点兼容旧 Agent 调用 `/v1/extract`；新中心兼容旧调用 `/v1/identify`。
   - [ ] 节点在模拟 40s 预算紧缩与 FLV 0 时长/尾损坏样本下不阻塞 Agent 文件删除、不把大文件误判短片。
   - [ ] 中心在模拟 VLM 502、配额耗尽、幻觉名称与不可信 payload 下稳定返回合法响应且零凭据泄露。
