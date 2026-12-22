# nekotoba

一台 Windows 显卡机器上常驻的本地转写服务：录音在本地转成带说话人的文字稿，跨录音认出同一个人，维护一张越用越准的词表；原始录音、文字稿、词表、人表都存进你自己的 WebDAV。agent（Claude Code、Codex）从任何一台机器经 MCP 读写。录音不出家门。

同一个仓库里还有 Mac 上的 [voicememo 客户端](#voicememo-客户端mac)：找语音备忘录里的录音、送去转写、把结果整理进 WebDAV 的 `content/`。

## 它做什么

| | 做什么 | 用什么 |
|---|---|---|
| 写字 | 录音 → 文字，30 秒一块 | Qwen3-ASR-1.7B（bf16） |
| 对时间 | 每个词在录音里的起止时间 | Qwen3-ForcedAligner-0.6B |
| 分人 | 按声纹把字分给说话人，参数锁死 | CAM++ + ERes2NetV2 两个声纹模型合用 |
| 认人 | 每条录音每个人一个平均声纹，跨录音相似度 ≥ 0.76 的归成同一个人，名字由人来填 | 同上的声纹 + 人表 |
| 词表 | 人名、单位名、产品名、圈内叫法。写之前当 context 喂给 Qwen，写完再按读音对一遍 | WebDAV 里的 `glossary.yaml`，agent 改 |

和通义听悟对比的实验（六条多人现场录音，约 231 分钟）：两家写得不一样的地方盲评本地 46 处对、听悟 20 处对；听悟把一句话劈给两个人的 84 处，本地接回 74 处；两小时的录音约 25 分钟跑完。不到一秒的插话（"对对对"）拆不出来，会并给前后的人——这是已知的、接受的毛病。

## 整体

```
Mac（语音备忘录）                 Windows · Docker Desktop（WSL2）              WebDAV
 voicememo ──── 上传录音 ────▶  nekotoba 容器（一个端口）                     nekotoba/
                                 HTTP：上传、任务、结果                         raw/          原始录音，只增不改
                                 MCP：给 agent                                  transcripts/  本地文字稿（含声纹）
                                 转整条录音：一次一条；开会：每 5 秒一轮 ──写──▶      glossary.yaml 词表
 agent（任何机器）◀──── MCP ────┘ 只看得到指定的那张卡                          people/people.yaml 人表
```

- 一个容器，两条线：转整条录音（任务排在 SQLite 里，一次一条）和开会（一次一场，见下）。显卡怎么分见“显卡和显存”。
- 语音备忘录只在 Mac 上，所以 Mac 上的 voicememo 负责把录音送过来；别的事都在服务里。
- WebDAV 是唯一的真相；容器的数据卷里只有任务记录、待处理音频和结果缓存，丢了能重建。

## 技术栈

| 层 | 选的 | 为什么 |
|---|---|---|
| 宿主 | Windows 11，Docker Desktop（WSL2 后端） | 显卡在这台机器上 |
| 显卡 | 只用一张卡（按 UUID 指定，例：RTX A2000 6 GB） | 另一张卡留给别的用途 |
| 镜像 | `python:3.12-slim` + vLLM 0.14（torch 2.9，cu128）+ ffmpeg | Linux 里不用再打 Windows 上那些补丁 |
| 模型 | Qwen3-ASR-1.7B、Qwen3-ForcedAligner-0.6B、CAM++、ERes2NetV2 | 实验选定；不装慢三倍、会切句的 MOSS，也不装字粗的 FunASR |
| 服务 | MCP 官方 Python SDK 的 streamable HTTP，HTTP 接口挂在同一个应用上 | 一个端口，HTTP 给客户端，MCP 给 agent |
| 任务 | SQLite 队列，一个 worker 线程 | 只有一张卡、一次一个模型，用不上 Redis/Celery |
| 存储 | WebDAV；模型从宿主机目录只读挂进来 | 模型几 GB，不进镜像 |
| 访问 | 除 `/health` 外都要 Bearer 令牌；只在内网 / Tailscale 里用 | 不开公网 |

## 显卡和显存

- **超了显存不报错。** Windows 驱动在物理显存用满时会悄悄借内存，慢四五十倍。WSL2 里的 CUDA 走的是同一个驱动，所以容器里在代码里设上限（见 `.env.example`）。
- **WSL 里 CUDA 报的"空闲"不是上限。** 它报的是 Windows 给每个进程的预算（6 GB 的卡约 5 GB），不扣别的进程用掉的。2026-12-22 在 A2000 上实测：报到 0 以后还能满速（约 240 GB/s）多用约 0.5 GB，物理显存（约 5.87 GB）满了才掉到 6 GB/s。驱动改成 MCDM 也一样，所以留在 WDDM。
- **三个模型一直都在卡上，不用换**（`gpu.py`）。空着时一共 4.3 GB，转录音时最多到 5.7 GB：

  | | 权重 | 在哪个进程 |
  |---|---|---|
  | 写字：Qwen3-ASR，vLLM，压到 8 位 | 2.6 GB | 单独一个，死了只重开它 |
  | 对时间：Qwen3-ForcedAligner，压到 8 位（`aligner.py`） | 0.9 GB | 主进程 |
  | 声纹：两个小模型 | 0.1 GB | 主进程 |

- **对时间也压到 8 位，三个才放得下。** 不压是 1.75 GB，以前每转一条录音都要把写字的关掉、算完再装回来，一次一分多钟。压完和不压的逐词比（两条录音，7 万个词）：98% 的起止时间一模一样，99.7% 差不超过 0.08 秒（模型自己的最小刻度）。
- **显存按需拼接要开着**（`Dockerfile` 里的 `PYTORCH_CUDA_ALLOC_CONF`）。不开，转录音时峰值 5.91 GB，正好顶到上限，一超就慢几十倍；开了少 0.2 GB。
- **声纹按批算。** 一个一个算，显卡大半在等 CPU 发任务，占了转一条录音六成的时间。一样长的凑成一批，快 6 到 8 倍，同样的字分出来的人和一个一个算的一样（3.6 小时那条差 0.07%）。
- **转一条要多久**（2026-12-22，A2000）：21 分钟的录音 45 秒，3 小时 37 分的 6 分 13 秒，整条算约 28 到 35 倍实时；写字占其中一半左右。
- **写字用 vLLM，不用 transformers。** transformers 每写一个字都要从 CPU 发几百个小任务，一个核跑满、显卡只用三成，约 5 倍实时；vLLM 约 54 倍。压到 8 位和不压只差 1% 的字，66 处考题写对的不比原来少。压到 4 位会变 9% 的字，没用。
- **开会优先。** 会一开，旧录音做完手上这一小步（最多几秒）就停在原地等，散会接着做。
- 写 WebDAV 在另一个线程，不挡下一条。那个线程先写新转完的；没写成的隔 30 分钟再试，之后每次翻倍、最多隔 4 小时，一次补一条，补完回头先看有没有新的。
- 启动时断言"只看得到一张卡、名字里有 `NEKOTOBA_GPU_MATCH`"，不对就不干活，`/health` 会报出来。

## 开会

`voicememo meet "周会" --with 张三 李四`：Mac 收麦克风，服务每 5 秒出一次"谁说了什么"，Ctrl-C 散会。

- **一轮**（`meeting.py`）：找停顿 → 算声纹和名单比 → 在停顿和换人处切开 → 写字。声音收齐到出字，中位 1.1 秒，最慢 1.3 秒（2026-12-22，A2000，写字模型在卡上时）。写字模型不在卡上就开会，要先等它装好，约一分钟，期间的声音照收，装好后一次补上。
- **定稿和草稿**：最近 10 秒是草稿，每轮连着新声音整体重写；更早的定稿，字不再变。死切 5 秒，66 处考题只写对 19 处；这样做写对 38 处，和整段转写（37 处）一样。
- **停顿只决定在哪切**，不拿来丢声音；丢了会少一成的字。
- **名单**：`--with` 给名字、`--count` 给人数，声纹从人表里取；两样都给了，再多出来的声音记成"其他声音"，不算人。人表里没有的，开口后先叫"新人1"，告诉它是谁以后，前面的话一起改过来。多报几个没来的人不影响。
- **认人的准头**：和整场转写比，名单齐全时一致 90%；不到一秒的插话认不准，会并给旁边的人。会后以整场重算的为准。
- **散会后**整场当成一条普通录音重算，开会时说过的名字记进人表（已经有名字的不改）。
- **不丢声音**：Mac 本机存一份，网断了从断的地方补送；服务中途重启，没开完的那场会当成录音转掉。
- **以后的功能怎么接**：读 `GET /meetings/{id}/events?after=N`。每条记录有连续的 `seq`：`line` 定稿一句、`draft` 当前草稿、`newcomer` 听到生人、`name` / `speaker` 改名和更正、`problem` 出了什么事、`end` 散会。

## 存在哪里

WebDAV 的 `nekotoba/` 下（和 voicememo 客户端共用；听悟时期的 `raw/`、`content/` 原样在里面）：

```
nekotoba/
  raw/2026/12/2026-12-21_1433_标题_0b9f3c2a.m4a          原始录音，只增不改
  raw/2026/11/2026-11-30_2318_标题_0b9f3c2a.docx         听悟时期的原文，照旧可读
  transcripts/2026/12/2026-12-21_1433_标题_0b9f3c2a.json  本地文字稿：逐词时间、说话人、各人的平均声纹、模型和词表版本
  glossary.yaml                                         词表
  people/people.yaml                                    人表：名字、出现在哪些录音的哪个说话人号
```

- 原始录音留着，是为了词表变好之后能重转旧录音。重转会覆盖 `transcripts/` 里的同名文件；文件里写明用的是哪版词表。重转变的只是字：有哪几个人、编号和声纹都沿用上一版，不加人；谁说的也照上一版，声音明显是另一个人的才改。所以人表和名字不会因为重转而变；旧的那版在任务表里记成 `replaced`，搜索只看最新的。
- 文件名规则和 voicememo 一样：北京时间、末尾 8 位是录音 ID 的前 8 位。
- **两个账户**：服务用一个只能看到 `nekotoba/` 的账户（OpenList 里基本路径设成 `/nekotoba`，`.env` 里 `NEKOTOBA_DAV_ROOT` 留空）；Mac 上的 voicememo 可以继续用原来的账户（`dav_root` 默认就是 `nekotoba`）。服务开着端口，被攻破时丢的只是这一个目录，不会连带同一个盘上的其他同步数据。

## 词表

`glossary.yaml` 一行一个词，可带说明：

```yaml
- term: OpenList
- term: Qwen3-ASR
- term: 示例科技
  note: 一家合作公司
```

- agent 整理笔记时发现文字稿写错的专有名词，用 MCP 的 `glossary` 加进来；之后可以用 `retranscribe` 挑录音重转。
- 每条文字稿记下词表的版本（哈希），方便对比加词前后；改了哪些字记在 `respelled` 里。
- **写完按读音再对一遍**（`spelling.py`）。词表喂给模型只是提示：读音一模一样的名字，声音帮不上忙，它还是会写成常见的那种（一个名字在词表里一直是对的，58 条里写对 18 次、写错 20 次）。所以写完以后，三个字以上、和词表里的词读音一样的，一律改成词表的写法；带字母的，空格和大小写不同也改。两个字的不这么改，撞音太多。
- 读音不一样、但总被听成那样的，写进词条的 `heard`；读音一样、但不许动的（另有其人），或者只是碰巧含着错的那几个字的更长的词，写进 `keep`：

  ```yaml
  - term: 示例系统
    heard: [事例戏桶]
  - term: 张小明
    keep: [张晓铭]
  ```
- 词表改了，旧稿跟着改一遍就行（MCP 的 `glossary`，action=apply，可以先 preview），不用重转；头一次改之前的原样，服务上留一份 `<任务号>.before.json`。
- 带着词表写，模型偶尔会不写听到的，把词表念一遍；声音太糊的地方，还会写到一半就停。服务发现了会把那一段不带词表重写（停在半路的先切成两半），所以那一段里的名字可能没改对。
- 没在词表里的名字，偶尔会被写成词表里的人，读音不一定像。所以文字稿里的一处人名不能单独当证据，要看是谁在说、前后说的什么。

## 认人

- **有谁、几个人，用户说了算**（`roster.py`）。送录音时带上名单和人数（`voicememo send --id … --with 张三 李四 --count 3`，人数连自己），或者转完再补（MCP 的 `attendees`，不用重转）。机器只把每句话对到人：先留认识的，再留说得多的；多出来的声音和谁很像就并给他，不然标成 `S0`（其他声音），字都留着。
- 读文字稿时，开头几行就是点名：认出了谁、要问谁（附时间和一句原话）、哪些声音没算人。他说了在场的人，像到 0.65 就提一句"像是谁"，他点头才算。
- **名单里有、却没听出来的人，会拿人表里的声纹在这场里再找一遍**（`diarize.seek`）。说得少的人常被并进说得多的人里：2026-09-21 一场 3 小时 37 分的会，七个人只分出三个。够像本人、又明显不是场上别人的，才分出来另给一个号；找过没有的，点名里写"拿声纹找过，没听到"，不硬安。2026-12-23 用 14 条真录音考过：把说得少的 38 个人藏进别人名下，全找了回来，八成多的话回到本人名下，给错的不到 1%；拿不在场的人试了 271 次，没有误认。
- 每小段的声纹在服务本地留一份（`results/<任务号>.pieces.npz`，一小时约 2 MB，不进 WebDAV），所以名单转完再补、再改都能找，也都能原样退回去。2026-12-23 以前转的没有留，要找得补上名单重转。
- 每条录音转完自动和人表对一遍，每个人有一个平均声纹，存在文字稿的 JSON 里。
- 跨录音相似度 ≥ 0.76、又不在同一条录音里的，归成同一个人（`P1`、`P2`…）。
- 人表里的名字只由人来填（MCP 的 `people`，action=name）；没填名字的人在文字稿里显示成 `P3（未命名）`。
- 说不够 8 秒、又对不上认识的人的，不进人表；用户说了人数的那条除外。

## 接口

HTTP（除 `/health` 外都要 `Authorization: Bearer <令牌>`）：

```
GET  /health                     显卡、队列、WebDAV
POST /recordings                 multipart：file，可选 name / title / recorded_at / source_id / force=1；people（名字用顿号隔开）、count（这场几个人）可选
GET  /jobs                       最近的任务
GET  /jobs/{id}                  一个任务（id 也可以是录音名）
GET  /jobs/{id}/transcript       文字稿 JSON

POST /meetings                   {title, people:[名字…], count} 开始一场会（一次一场），回 id
POST /meetings/{id}/audio?at=N   16 kHz 单声道 16 位的原始声音；at 是从第几个采样点开始，重发不会重复
GET  /meetings/{id}?last=60      现在的样子：定稿、草稿、有谁、延迟；id 写 now 就是正在开的
GET  /meetings/{id}/events?after=N&wait=20   第 N 条之后的记录，没有就等着
POST /meetings/{id}/name         {who:"新人1", name:"张三"}
POST /meetings/{id}/end          散会，整场排队重算
```

```bash
curl -H "Authorization: Bearer $NEKOTOBA_TOKEN" -F file=@会议.m4a -F title=周会 \
     -F recorded_at=2026-12-21T14:33:00+08:00 http://<服务地址>:8765/recordings
```

MCP（`http://<服务地址>:8765/mcp`，streamable HTTP，同样带令牌；回普通 JSON、不保持会话）：`status`、`transcripts`、`fetch`、`search`、`glossary`、`retranscribe`、`attendees`、`people`、`meeting`。

Mac 上给 Claude Code、Codex 登记的是本机桥接 `voicememo nekotoba-mcp`（stdio），不是这个地址：它把请求原样转给 `/mcp`，令牌每次从钥匙串取，不写进任何 MCP 配置（harness-sync 会把 MCP 配置明文同步到各台电脑）。直接登记 HTTP 地址在开着 Clash TUN 的 Mac 上连不上：走代理时 Clash 的直连绑在物理网卡上，到不了 Tailscale；不走代理时 Claude Code 自带的网络层报 EBADF（2026-12-21）。

## 部署

Windows 上：

1. 装好 Docker Desktop（WSL2 后端），**在桌面上打开它**（从 SSH 远程启动会落在后台会话里，断开就退出）。设置里打开开机启动，服务才能常驻。
2. 确认容器里看得到要用的那张卡：

```powershell
nvidia-smi --query-gpu=index,name,uuid --format=csv
docker run --rm --gpus "device=<那张卡的 UUID>" nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi -L
```

3. 把四个模型放进一个目录（`MODELS_DIR`），结构见 `.env.example`；第一次起服务前拷进 Docker 的卷：`docker compose --profile seed run --rm seed-models`（从 Windows 盘直接挂进容器，装一次模型要 69 秒；卷里几秒）。
4. 起服务：

```bash
cp .env.example .env              # 填 GPU_UUID、MODELS_DIR、NEKOTOBA_TOKEN、WebDAV
docker compose up -d --build      # restart: unless-stopped
docker compose logs -f
```

镜像构建时要能连上 PyPI（默认官方源；2026-12-21 实测那台机器上官方源约 4 MB/s、阿里云镜像只有 22 kB/s，`--build-arg PIP_INDEX_URL=…` 可改）、download.pytorch.org 和 GitHub；运行时只连 WebDAV。

- WebDAV 密码不要手写进 `.env`：`powershell -NoProfile -ExecutionPolicy Bypass -File scripts\set-secret.ps1 NEKOTOBA_DAV_PASSWORD`，提示输入、不显示，写完用这个账户连一次 WebDAV。从 Mac 经 SSH 运行要加 `ssh -t`。
- **Docker Desktop 本身的启动、重启、停止只能在 Windows 桌面上做**，不要经 SSH 运行 `docker desktop start/restart` 或直接启动它的 exe：那样它会跑在 SSH 的后台会话里，取不到 Windows 凭据，后台服务崩掉，弹一个谁也看不见的报错框（选项之一是"恢复出厂设置"，会清掉镜像和模型卷）。2026-12-21 踩过。
- 容器要有 IPv6 才走得了直连（见[网络](#网络)）：`compose.yaml` 给默认网络开了 `enable_ipv6`，出去由 Docker Desktop 经宿主机转发，宿主机要有 IPv6。改了网络设置要先 `scripts\dc.ps1 down` 再 `up -d`，网络才会重建；数据卷不受影响。
- 从 Mac 经 SSH 操作 compose，用 `scripts\dc.ps1` 代替 `docker compose`（参数一样，如 `scripts\dc.ps1 up -d`）。直接用 `docker compose` 会报 "A specified logon session does not exist"：docker 会去 Windows 凭据管理器取登录信息，SSH 会话里取不到。

## 开发

```bash
uv run --python 3.12 --with pytest --with pyyaml --with numpy --with scipy --with scikit-learn --with starlette --with pypinyin pytest -q
```

## 还没做的

- 跟会：会议中按块送音频、增量出字，块之间的说话人号用声纹接上。
- Mac 上新录音自动送：现在用 voicememo 或上面的 curl 手动送。
- 视频的截图：听悟会按画面变化截图，本地这套没有。

---

## voicememo 客户端（Mac）

把 Mac 上“语音备忘录”的录音交给通义听悟转写，转写完立刻取回原文 docx，存进你自己的 WebDAV；再由 agent 按需要整理进 `content/`。

它只做确定性的事：找录音、上传、等转写、取回原文、核对、记录、按段读回来、找词、读写 content。理解和整理（摘要、专题、备份）由 agent 按 [skill/SKILL.md](skill/SKILL.md) 来做。

### 存在哪里

WebDAV 下的 `nekotoba/`（`config.toml` 里的 `dav_root`，默认就是它）：

```
nekotoba/
  raw/2026/11/2026-11-30_2318_标题_0b9f3c2a.docx          听悟导出的原文，只增不改
  raw/2026/12/2026-12-09_1433_标题_a9c07413.docx          视频任务的原文，听悟截的图嵌在里面
  raw/2026/12/2026-12-09_1433_标题_a9c07413.frames.json   视频任务的画面清单：每张图的时间和听悟的摘要
  content/                                               自由整理，怎么组织写在 content/README.md 里
```

- 文件名里的时间按**北京时间**（可以改）。不用设备时区，也不用语音备忘录文件名里的时间：设备时区不一定是你当时所在地；文件名的年份按周计，年底几天会写成下一年。
- 文件名末尾 8 位是录音 ID 的前 8 位。靠它认出“这条已经进过 raw”，本机记录丢了也不会重复上传。
- 听悟里的任务名和文件名一样，方便对照。不是 voicememo 传的任务（比如在听悟网页上手动传的）用 `import` 取回：时间取听悟收到它的时间，标题取任务名，末尾 8 位取任务 ID（transId）的 sha256 前 8 位，同一个任务永远得到同一个名字。

### 安装

```bash
scripts/magpie-install.sh
```

它把命令装到 `~/.local/bin/voicememo`，把 skill 和 MCP 服务交给 Magpie，Claude Code 和 Codex 都能用（MCP 只留在这台 Mac）。重复运行就是更新。已经开着的 agent 会话要重开才能用上新的工具。

第一次用：

1. 给运行它的终端（和 agent）开“完全磁盘访问权限”（系统设置 → 隐私与安全性），否则读不到语音备忘录。
2. `voicememo storage login`：输入 WebDAV 密码（不显示），存进钥匙串（服务名 `voicememo-dav`）。也可以加 `--from-magpie`，从 Magpie 的同步配置导入（地址和账户要一致才会导入）。
3. `voicememo storage init`：建好 `raw/` 和 `content/`。
4. 听悟要在 browser-sessions 里保持登录。`voicememo status` 能看到；登录失效了运行 `voicememo session open`，在打开的页面里重新登录。

### 用法

```bash
voicememo scan                                   # 最近 7 天的录音和状态
voicememo scan --since 2026-11-01 --until 2026-12-01
voicememo status                                 # 听悟登录、剩余时长、WebDAV、没做完的录音、后台任务
voicememo archive --last 2d                      # 只列计划，不上传
voicememo archive --last 2d --yes                # 上传、等转写、取回原文存进 raw
voicememo archive --id 0b9f3c2a --yes --no-wait  # 只上传，之后用 pull 取回
voicememo pull                                   # 取回转写中的录音
voicememo import                                 # 听悟默认文件夹里还没进 raw 的任务（比如网页上手动传的）
voicememo import --name meeting_01               # 取回一个：只列计划
voicememo import --name meeting_01 --yes         # 存进 raw；视频的话连画面清单一起存
voicememo fetch 0b9f3c2a                         # 按段读原文
voicememo fetch 0b9f3c2a --segments 3-5 --json
voicememo search 预算 审批 --since 2026-11-01     # 一段话里同时有“预算”和“审批”
voicememo content ls                             # content 里的文件和 version
voicememo content read notes/2026/11/x.md
voicememo content write notes/2026/11/x.md --file x.md --expect <version>
voicememo content pull                           # 整份拉到 ~/.voicememo/content，大改时用
voicememo content push --dry-run                 # 看要推什么；去掉 --dry-run 才推
voicememo session open                           # 听悟登录失效时，在浏览器里重新登录
voicememo archive --file ~/Downloads/会议.m4a --title 周会 --time '2026-11-29 14:00' --yes
voicememo archive --file ~/Downloads/屏幕录像.mp4 --title 周会 --time '2026-12-09 14:20' --yes   # 视频也行
```

- 时间范围：`--since`（含）和 `--until`（不含）按北京时间理解；也可以用 `--last 6h`、`--last 2d`，或者 `--id`（可写多次）。
- “最近删除”里的录音默认不算，要算就加 `--include-deleted`。短于 3 秒的录音跳过。
- `scan` 里的状态：未转写、上传中断、转写中、已进 raw、失败、太短、最近删除。
- `archive` 不加 `--yes` 只列计划。上传前会检查听悟是否登录、剩余时长够不够。
- content 里改、删已有的文件要带上读到的 version（`--expect`），对不上就不动，不会覆盖别人的改动。`push` 前会核对远端在 `pull` 之后有没有被改过；本地删掉的文件只有加 `--delete` 才会在远端删掉。

### 视频和画面

`archive --file` 收音频，也收视频（mp4、mov、m4v、mkv、avi、wmv、flv、webm）。视频上传时标成视频，听悟会按画面变化自动截整屏图（它叫“PPT 提取”），并且：

- **图**嵌在导出的 docx 里，随 raw 原样保存，不重复存。读的时候从 docx 里抽出来放进本机缓存 `~/.voicememo/cache/frames/<短ID>/f01.png …`，格式按内容判断（docx 里叫 .jpeg 的图其实是 PNG）。
- **画面清单**（每张图的序号、在视频里的时间、听悟写的摘要）存在 raw 里和 docx 同名的 `.frames.json`，取回时存一次，只增不改。听悟的任务被删了它也还在。
- `fetch` 把图挂在它前面最近一段发言之后：每张给序号、时间、摘要和本机 PNG 的路径；只抽这次读到的段落里的图。`search` 也会找图的摘要，命中写成“画面 4 · 03:25（#3 附近）”。
- 听悟的“摘要”是那段时间里**说了什么**的摘要，不是对画面内容的描述；图里有什么（页面、文字、屏幕上的时钟）要自己看图。
- 画面比转写晚做完时，`archive` 和 `import` 会等画面做完再取回：现在导出的 docx 里会缺图，而 raw 只增不改，补不回来。
- 听悟不一定出图：音频没有；视频要看内容。2026-12-09 实测，一个真的屏幕录像（10 分钟）出了 11 张；用同样的截图合成的静态幻灯片视频（27 秒、110 秒）听悟都说“没找到 PPT”。没有图就不写画面清单。
- 手动传到听悟网页上的任务，用 `import` 取回；取回时图和画面清单一起存。已经在 raw 里的 docx 不动，只补缺的画面清单。
- 整理成笔记时，agent 在笔记里多写一节“画面”：只写图比文字稿多出来的东西（“这里”指屏幕上的哪一块、屏幕上的字和规则、前后画面的变化），每条带 `[F3 03:12]` 这样的引用（第 3 张图、视频里的 3 分 12 秒）；值得留的三五张图放进 `content/assets/<短ID>/`，其余的在 raw 的 docx 里。整屏里有别人的聊天、系统通知或成片的姓名名单的图不放进去，只写文字。细则在 [skill/SKILL.md](skill/SKILL.md) 的“整理有画面的录音”，第一份例子是 `content/notes/2026/12/2026-12-09_1433_meeting_01_a9c07413.md`。
- 整屏截图会带上浏览器标签页、书签、任务栏……里面常有私人内容：只放你自己的 WebDAV，别发到别处。

### 给 agent 用（MCP）

`voicememo mcp` 以 stdio 方式提供 MCP 工具，名字和命令一样：`scan`、`status`、`archive`、`pull`、`import`、`fetch`、`search`、`content`。

- `archive` 不带 `confirm` 只给计划；带 `confirm=true` 时检查登录和剩余时长，然后把上传、等转写、取回放到**后台进程**里做，马上返回（Codex 的工具调用默认 60 秒就超时）。后台进程跑的就是 `voicememo archive --id … --yes`，日志在 `~/.voicememo/logs/`，`status` 会带上最后几行。
- `import` 不带名字列出还没进 raw 的听悟任务；带 `name` 或 `trans_id` 给计划；带 `confirm=true` 放到后台做（`voicememo import --yes --trans-id …`）。
- 同一时间只跑一个 archive、pull 或 import，不管是终端里跑的还是后台的。
- agent 怎么用这些工具、怎么整理 content，写在 [skill/SKILL.md](skill/SKILL.md)。

### 怎么和听悟打交道

- 听悟的请求都交给另一台机器（config.toml 里的 `sessions_host`）上的 browser-sessions，在已登录的浏览器里发出。本机不保存听悟的 cookie。
- 每次运行自己开一条 SSH 隧道到 browser-sessions（随机端口，用完就关）。令牌从 k8s Secret 读进内存，不落盘；它只能调用 `tingwu/health`、`tingwu/api`、`common/fetch`。
- 音频用听悟给的 STS 临时凭证从本机直传 OSS，不经过那台机器。
- 原文 docx 下载到本机，再写进 WebDAV，写完核对大小。raw 里已经有同名文件就保留原文件。
- 听悟转写的时间不稳定：几秒的录音一般十几秒，偶尔要七八分钟。

### 网络

WebDAV 服务器有 IPv6（直连）和 IPv4（经中转，握手要 0.7 秒，直连 0.15 秒）两个地址。先走 IPv6，不通再走 IPv4；退到 IPv4 时记在 `~/.voicememo/net.json`，一小时之内先走它。

- 不交给系统挑，因为中转那条上传极慢：2026-12-22 在 Windows 显卡机上实测，IPv6 传 37 MB 用 4.4 秒，IPv4 每秒只有 51 到 65 KB，几十 MB 的录音写不完就断。系统又常常先挑 IPv4（容器里的 IPv6 是内网地址，按默认规则排在 IPv4 后面）。
- 只记一小时：在中转上多待一天，大文件就一天写不进去。
- 一条坏了时 TCP 照样能连上、TLS 握手却会失败（2026-12-01 实测），requests 不会因此换地址，所以由这里换。

### 本机文件

都在 `~/.voicememo/`（可以用环境变量 `VOICEMEMO_HOME` 改）：

- `state.json`：每条录音做到了哪一步（uploading → transcribing → done，出错是 failed），以及听悟的原始状态码。中断后再运行会接着做。
- `cache/`：读过的原文和画面清单（`cache/raw/…`），以及从视频的 docx 里抽出来的图（`cache/frames/<短ID>/`）。
- `content/`：`content pull` 默认拉到这里。
- `logs/`、`job.json`、`job.lock`：后台任务的日志、最近一个任务的结果、同一时间只跑一个任务用的锁。
- `oss-checkpoints/`：大文件分片上传的断点。
- `net.json`：WebDAV 能用的线路。
- `config.toml`：WebDAV 地址和 browser-sessions 所在机器必须写在这里，其余是覆盖默认设置，例如

```toml
dav_url = "https://dav.example.com/dav/"   # 必填，没有默认值
sessions_host = "100.x.y.z"               # 必填：跑 browser-sessions 的机器（SSH 用）
timezone = "Asia/Shanghai"
lang = "cn"        # cn 中文、en 英文、ja 日文、cant 粤语、cn_en 中英混合
speakers = 0       # 区分说话人（听悟的取值）：-1 不区分、1 单人、2 两人、0 多人
min_seconds = 3.0
```
