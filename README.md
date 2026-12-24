# Q4-4070 v1.0.1

在 Windows x64 上用 12 GB 显存运行 Qwen4-35B-A3B，供中文问答、编程和本地 Agent 调用。实测平台为 RTX 4070、i5-12400F 和 64 GB 内存。Rust 管理模型加载、显存预算、Qwen 对话模板、DFlash2 验证和回滚、工具调用、前缀复用和 HTTP 服务。模型计算使用 llama.cpp b13132 的 CUDA 动态库。

[下载正式版源码](https://github.com/ap1529921128-design/Q4-4070/releases/latest) · [变更记录](CHANGELOG.md) · [实机记录](实机记录.md) · [开发与发版](CONTRIBUTING.md) · [MITNC-1.0 许可](#许可证)

普通中文开发任务可以从「启动思考版」开始。批量代码补写和工具调用可选「启动极速版」。两者共用路线 A 的模型和草稿。已有 UD-Q4_K_XL 权重可直接走路线 B。

## 致谢

- 感谢 **1314521gjy** 的 [engine-tuning-kit](https://github.com/1314521gjy/engine-tuning-kit)。我们参考了它的显存分层、投机解码和 KV 量化调优方法，并在 RTX 4070 上实测了不同批次、缓存预算和上下文长度。
- 感谢 **nihilityer** 的 [niq](https://github.com/nihilityer/niq) 和 [Qwen4 INT6 权重](https://www.modelscope.cn/models/nihilityers/Qwen4-35B-A3B-int6)。其 Intel Arc 特化引擎和专家权重布局启发了本项目的 CUDA 解包验证与 Q6_K 转码实验。日常入口使用 GGUF 权重。

感谢 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/tree/b13132) 提供 GGUF 加载、CUDA 运算和上下文管理接口。后端版本、第三方许可与实验范围见 [第三方说明](THIRD_PARTY_NOTICES.md)。

## 从源码启动

在项目根目录打开 PowerShell。按需求准备一套模型即可。极速、思考和长上下文入口使用同一套 IQ3 文件。常规入口使用另一套 UD 文件。仓库只包含源码、脚本和记录。

1. 安装 Windows x64 的稳定版 Rust MSVC 工具链及 Visual Studio C++ 构建工具和 Windows SDK。本次验证使用 Rust 1.96。运行下列命令构建，首次需要连接 Cargo 软件源。构建和 Rust 测试可在准备模型之前完成。

   ```powershell
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
   .\q4-4070.exe --version
   cargo test --locked --release
   ```

2. 从 [llama.cpp b13132](https://github.com/ggml-org/llama.cpp/releases/tag/b13132) 取下表两个 Windows x64 CUDA 12.4 压缩包，将内容合并到 `runtime\b13132\`，使 `llama.dll`、`ggml-cuda.dll`、`cudart64_12.dll` 等在同一层。程序按此版 ABI 传递结构体，启动时核对三个核心 DLL。可用 `Get-FileHash 文件名` 检查下载的压缩包。

   | 文件 | 上游 SHA-256 |
   | --- | --- |
   | `llama-b13132-bin-win-cuda-12.4-x64.zip` | `5f65acd7c7f9c00be902b79d7fc40d405203c2bd3447672f331f5b237d99aeb9` |
   | `cudart-llama-bin-win-cuda-12.4-x64.zip` | `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6` |

3. 准备下面两条路线中的一条。默认目录相对于构建脚本复制到项目根目录的 `q4-4070.exe`。运行库和模型也可从其他位置加载。

### 路线 A · 极速、思考和长上下文

从 [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5b8788d17dd22efd7ba0b78c05ac2d02ce35a121) 获取 IQ3_XXS 和 Q8_0 嵌入表，合计约 34.74 GiB。再从 [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) 取配置和 BF16 权重。按下面的相对路径放置。

```text
models/
  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf
  DFlash2/config.json
  DFlash2/model.safetensors
```

在安装了 NumPy 的 Python 环境中运行下列命令。转换需要约 412 MiB 额外空间，默认写入 `models\qwen4-dflash2-q8.gguf`。已有同名文件时转换器会退出，可用 `--out` 指定新文件。只需要转换一次。

```powershell
python -I -X utf8 .\tools\prepare_dflash.py
.\q4-4070.exe check --model ".\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" --ple ".\models\ngram\Qwen4-35B-A3B-ngram-Q8_0.gguf" --draft dflash2 --ctx 8192 --batch 512
.\启动极速版.cmd
```

### 路线 B · 常规服务和终端对话

从 [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL) 取 `00001` 和 `00002` 两片，保留原名放在 `models\` 目录下，合计约 33.75 GiB。这条路线可直接使用后缀预测。

```powershell
.\q4-4070.exe check
.\启动服务.cmd
```

### 复用已有文件

| 环境变量 | 用途 |
| --- | --- |
| `Q4_RUNTIME_DIR` | llama.cpp DLL 所在目录，命令行可用 `--runtime-dir` 覆盖 |
| `Q4_IQ3_DIR` | 三个 IQ3 脚本和转换器使用的目录，含 IQ3 首片和 ngram 子目录 |
| `Q4_UD_MODEL` | 常规服务使用的 UD 首片完整路径，命令行可用 `--model` 覆盖 |
| `Q4_DRAFT_MODEL` | 草稿 GGUF 完整路径，命令行可用 `--draft-model` 覆盖 |

在同一 PowerShell 窗口设置环境变量后运行脚本。转换器默认优先使用 IQ3 首片的分词信息，也可用 `--target` 指定首片，`--draft` 指定含 `config.json` 和 `model.safetensors` 的目录。自选首片时用 `--draft dflash2` 显式启用草稿。

### 验收

在服务就绪后另开 PowerShell，保持测试时服务空闲。以下脚本仅向回环地址发送模拟目录数据。它检查普通请求和 SSE 的工具编号校验、两个乱序结果的归属、调用参数、工具回填、用量和完成事件。末尾的连续往返时间可能受缓存影响，历史基准将不同任务穿插运行。

```powershell
Invoke-RestMethod 'http://127.0.0.1:8464/health'
python -I -X utf8 .\tools\smoke_agent.py --rounds 3
```

工具由客户端执行。回填时保留助手消息里的 `tool_calls`，每次调用紧跟一条带对应 `tool_call_id` 的结果。同组结果可乱序。编号未知、重复、缺少回填或出现孤立结果时返回 HTTP 400。仅为兼容旧客户端，单个调用和单个结果均省略编号时可按位置配对。

## 启动

先退出 Seppia 或 Strata，等显卡空闲后选择一个入口。引擎使用同一个本机启动互斥锁。按 Ctrl+C 结束服务。若命令窗口要求确认，输入 Y。

| 入口 | 权重与适用范围 |
| --- | --- |
| [启动极速版](启动极速版.cmd) | GSQ-RCO IQ3_XXS、单独的 Q8_0 嵌入表、DFlash2，8,192 token，批次 512。实测区间合并和工具结构生成最快。 |
| [启动思考版](启动思考版.cmd) | IQ3_XXS、DFlash2，16,384 token，批次 512，`--profile agent`。中文开发、条件计算、磁盘判断优先用这个入口。 |
| [启动长上下文](启动长上下文.cmd) | IQ3_XXS、主模型 Q4_0 KV、DFlash2，278,528 token，批次 512。277,311 token 合成日志的首次处理约 4 分 15 秒。 |
| [启动服务](启动服务.cmd) | UD-Q4_K_XL、16,384 token，批次 1,024。自动选择本地 DFlash2，缺少草稿文件时改用后缀预测。 |
| [本地对话](本地对话.cmd) | 常规配置的终端多轮聊天。`/clear` 清空，`/exit` 退出。 |

各服务入口共用 `http://127.0.0.1:8464/v1`，客户端模型 ID 为 `qwen4-4070`。`/health` 返回引擎版本和运行状态，`/v1/models` 返回服务别名，`/v1/stats` 可查版本、实际 GGUF、profile、KV、草稿器、批次、缓存预算和最近一次成功请求。单实例串行推理，最多排队四个请求。上下文由输入、输出共享，默认最多生成 1,024 token，思考也占用生成额度。

```powershell
$body = @{
    model = 'qwen4-4070'
    messages = @(@{role='user'; content='本次扫描只允许读取。只输出 JSON 对象，用 path 表示路径 D:\示例，用布尔值 read_only 表示是否仅允许读取。'})
    q4_agent = $true
    response_format = @{type='json_object'}
    temperature = 0
    max_tokens = 768
} | ConvertTo-Json -Depth 8
$response = Invoke-RestMethod -Uri 'http://127.0.0.1:8464/v1/chat/completions' -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$response.choices[0].message.content
Invoke-RestMethod 'http://127.0.0.1:8464/v1/stats'
```

## 请求控制

- 默认温度 0。常规和极速版默认直答。`--profile agent` 默认启用 `q4_agent`，无工具时使用 `reasoning_effort: "low"`，提供可用工具时默认直答。客户端可传 `reasoning_effort: "off"` 或 `enable_thinking: false` 关闭思考。优先级依次为 `chat_template_kwargs.enable_thinking`、`enable_thinking` 和 `reasoning_effort`。思考片段在 `reasoning_content`，正式回答在 `content`。
- `q4_agent: true` 为没有 system 或 developer 消息的 Qwen4 请求添加中文开发助手指令。具体措辞见 [chat.rs](src/chat.rs)。思考版可用 `q4_agent: false` 关闭这条附加指令。
- `q4_draft_tokens` 可指定 0～7。0 关闭预测。DFlash2 每轮最多提出 7 个，后缀最多 4 个。`q4_draft_min_prob` 控制 DFlash2 置信度下限，默认 0.5。主模型逐位验证，只提交连续匹配的前缀，首个分歧由主模型决定。正温度时逐 token 采样。切换是否启用神经草稿会清空旧的双模型快照。
- `response_format: {"type":"json_object"}` 约束为 JSON 对象。JSON 约束和工具选择互斥。思考结束后语法约束才生效，贪心时先检查最高分候选，候选不合法才对全词表应用语法。请检查 `finish_reason`，达到长度上限时可能只收到部分 JSON。
- Qwen4 支持纯文本、代码、SSE、`tools`、`tool_choice` 的 auto / none、结构化 `tool_calls` 和工具结果回填。函数定义只提供候选名称与顺序，模型负责选取参数，客户端负责执行。工具解析检查名称、必填项、顶层类型和枚举。其他 Qwen 架构走纯文本 ChatML。图像输入与任意 JSON Schema 尚未实现。
- 服务保留活跃序列，以及提示末尾和中间批次边界的两份内存快照。两份合计最多 768 MiB，并按可用物理内存和可提交内存动态收缩。大输入可只保留较短快照。快照包含主模型和草稿 KV。逐 token 精确检查后复用最长匹配。`snapshot_mib` 是两份快照的总大小，`shared_prefix_tokens` 是备用前缀长度，实际命中长度看 `reused_tokens`。
- `decode_tok_s` 计算首末生成 token 间速度，低于两个 token 时为 null。`ttft_s` 计到模型采出首 token，流式工具调用需等参数完整才交付。`tool_draft_accepted` 是 `spec_accepted_tokens` 的一部分。

### 结构化结果

把下面的对象作为请求的 `response_format`，同时在问题中说明各字段含义。示例要求三个整数，适合提取三个编号。

```json
{
  "type": "json_schema",
  "json_schema": {
    "name": "codes",
    "schema": {
      "type": "array",
      "items": {"type": "integer"},
      "minItems": 3,
      "maxItems": 3
    }
  }
}
```

[支持的 Schema 子集](src/schema.rs) 包含 object、array、integer、number、boolean、string、null。数组可指定同类型 items，定长时 minItems 和 maxItems 应相等且在 0～64 之间。固定对象需有 properties、列出所有字段的 required 和 `additionalProperties: false`，按声明顺序生成。支持嵌套，最多 8 层深度和 128 个节点。超出子集返回 400。字段类型与长度约束只检查格式，业务值还需校验。

## 权重和调参

```powershell
.\q4-4070.exe check
.\q4-4070.exe --help
.\q4-4070.exe serve --draft off
.\q4-4070.exe serve --load ram --ctx 16384 --cache-mib 5632 --batch 512 --draft suffix --gpu-sampling off
```

命令各自独立。`check --model "首片路径"` 检查模型架构、分片编号、张量边界、内存预算、CUDA 与 DLL。还需通过 `ask` 或服务实测来确认权重可推理。默认权重位置见路线 B。独立嵌入表使用 `--ple "第二片路径"`，示例见极速版脚本。模型接口别名固定，具体文件由 `/v1/stats` 给出。

| 参数 | 作用 |
| --- | --- |
| `--load auto` | 内存映射，按需读大型分层嵌入表，可提交内存充足时由后端锁定可用专家。预算不足时自动回退至 mmap。 |
| `--load mmap` | 可分页的文件映射，冷页访问会增加耗时。适合先核实更大模型的功能。 |
| `--load ram` | 将主机张量完整读入内存，启动时需要更多可提交内存。 |
| `--cache-mib` | 专家缓存上限，默认 6,528 MiB。取全卡与当前进程可用显存的较小值，预留主干、KV 与工作区，再向下对齐到 128 MiB。 |
| `--draft` | auto、dflash2、suffix、off。显式 DFlash2 仅适用于匹配词表及层结构的 Qwen4-35B-A3B。 |
| `--batch` | 128、256、512、1024 或 2048。DFlash2 用 128 行分块读取 GPU 层特征。 |
| `--cpu-share` | CPU 分担的专家缓存未命中比例，默认 0。 |
| `--ctx` | Qwen4 支持 2,048～278,528，其他架构上限 65,536。取 256 的倍数，同时受模型及可用显存限制。 |
| `--kv` | 主模型默认 f16。Qwen4 可选 q8_0 和 q4_0，草稿保持 f16。长窗口会挤占专家缓存，短任务优先使用 8K 或 16K。 |

## 离线重建与可选试验

依赖已缓存时可用 `.\build.ps1 -Offline` 重建。默认中间文件位于 target 目录，可设置 CARGO_HOME 与 CARGO_TARGET_DIR 复用缓存。重新转换草稿或运行量化试验需要本机 Python、NumPy。DFlash2 转换器只从本地目标 GGUF 复制分词元数据，并将本机 BF16 草稿的二维矩阵转成 Q8_0。主模型与草稿共享词嵌入和输出头。

```powershell
python -I -X utf8 .\tools\prepare_dflash.py
python -I -X utf8 .\tools\eval_agent.py --out .\agent-run.jsonl
python -I -X utf8 .\tools\eval_agent.py --agent --structured --out .\agent-format-run.jsonl
python -I -X utf8 .\tools\eval_agent.py --agent --additional --effort low --limit 768 --out .\agent-extra-run.jsonl
python -I -X utf8 .\tools\inspect_remote.py --quant UD-IQ3_XXS UD-IQ2_XXS
python -I -X utf8 .\tools\inspect_remote.py --fit-dir . --ctx 8192 16384 32768 --quant UD-IQ3_XXS
python -I -X utf8 .\tools\probe_int6.py --nvrtc "$env:CUDA_PATH\bin\nvrtc64_120_0.dll"
python -I -X utf8 .\tools\niq_q6.py --modelscope --layers 0 --out .\mix-l0.gguf --dry-run
```

INT6 工具需要原版 UD-Q4_K_XL 首片，NVRTC 参数按本机 CUDA Toolkit 中的实际 DLL 路径填写。评分脚本需要已启动的本机服务，结果文件使用新名称。中断后用 `--resume` 核对设置并继续，`--width 0` 关闭投机，`--precise` 明确去重题的二元组格式。`inspect_remote.py` 读取 ModelScope 列表和有限范围的真实 GGUF 文件头，默认检查 Qwen3.5-122B-A10B。`--fit-dir` 选择 NTFS 临时目录，以稀疏文件保存文件头，调用 b13132 的 `llama-fit-params --fit-print on` 估算主机和 GPU 张量、上下文和计算工作区的占用。估算时专家缓存设为零，临时目录自动清除。

`probe_int6.py` 从 ModelScope 分段读取三个真实专家及对应 BF16 数据，用现有 NVRTC 编译 [CUDA 内核](tools/niq_expert.cu) 并对照 NumPy。`niq_q6.py` 可从本地分片目录 `--local` 或 ModelScope 逐层读取，按 600 MiB/层计算下载量。`--dry-run` 只核算体积。把 `--layers 0` 换成 `--all-layers` 可转换 40 层，按块直接写入新的首片，输出体积 27.71 GiB。用 `--model` 指定输出，`--ple` 传入原 UD 模型的 `00002-of-00002.gguf`，显式指定 `--draft dflash2`。实验模型沿用本地量化主干和嵌入表，所选层全部专家来自 niq 并重新编码为 Q6_K。

## 版本与依赖

正式版本从 `v1.0.0` 开始。每次合入主分支的变更都在 [CHANGELOG.md](CHANGELOG.md) 中按版本和日期记录。评分结果写入 `engine_version`，升级后请使用新的结果文件。构建依赖由 [Cargo.lock](Cargo.lock) 固定。运行库、模型与 CUDA 组件由各自的上游发布。

## 许可证

自 v1.0.1 起，Q4-4070 的原创代码、脚本和文档采用 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)，著作权归各贡献者所有。这是一份[源码可用许可](https://github.com/the-shop/mitnc)。第 2 节将 Anthropic、其关联方以及条款列明的人员和系统排除在授权范围外。

- 获得授权的个人和企业可以使用、修改、分发和销售本项目。复制全部或实质性部分时须保留版权声明、授权声明和第 2 节。
- 再分发、再许可和衍生作品须继续遵守第 2 节。不得向被排除方转授、转让、出售或在知情的情况下提供本项目及其衍生成果。
- 独立用户可为自身目的自行选择工具。Anthropic 及其关联方不会因此获得保留项目内容、用其训练或评估模型等权利。具体条件见 [LICENSE 第 2 节](LICENSE)。

上游代码、第三方依赖、模型权重和运行库适用各自的许可。详见[第三方说明](THIRD_PARTY_NOTICES.md)。
