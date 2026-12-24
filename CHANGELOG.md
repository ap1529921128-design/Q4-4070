# 变更记录

每个版本对应一次独立合入，按新到旧排列。版本规则与验收步骤见 [开发与发版](CONTRIBUTING.md)。早期 0.1 和 0.2 的数据留在 [实机记录](实机记录.md)。

## 1.0.1 - 2026-12-24

- 本项目的原创代码、脚本和文档自本版起采用 [MIT + NO CLAUDE License（MITNC-1.0）](https://github.com/ap1529921128-design/Q4-4070/blob/v1.0.1/LICENSE)。符合条件的个人和企业可商用、修改和分发。Anthropic 及第 2 节定义的相关方被排除在授权范围外。
- Cargo 的 `license-file` 指向根目录的 `LICENSE`。上游代码、依赖、权重和运行库适用[各自的许可](https://github.com/ap1529921128-design/Q4-4070/blob/v1.0.1/THIRD_PARTY_NOTICES.md)。
- 本版兼容 v1.0.0 的启动脚本、命令行和 HTTP 接口。升级后运行评分工具时请使用新的结果文件。

## 1.0.0 - 2026-12-24

首个公开源码版本，面向 Windows x64、RTX 4070 12 GB 和 Qwen4-35B-A3B。

下载 [v1.0.0 源码包](https://github.com/ap1529921128-design/Q4-4070/archive/refs/tags/v1.0.0.zip)，解压后按 [README](https://github.com/ap1529921128-design/Q4-4070/blob/v1.0.0/README.md) 构建。模型和 CUDA 运行库需另行准备。各项测速的硬件、权重和版本见 [实机记录](https://github.com/ap1529921128-design/Q4-4070/blob/v1.0.0/实机记录.md)。

### 推理与服务

- 提供极速、思考、长上下文、常规服务和终端对话五个入口，支持复用本地 GGUF、草稿模型与 llama.cpp b13132 运行库。
- 支持 DFlash2 投机解码、后缀预测、MoE 专家缓存、量化 KV 和前缀快照复用。
- 提供本机聊天接口、SSE 流式回复、思考内容分离、JSON 约束、工具调用与工具结果回填。
- 通过 `--version`、`/health` 和 `/v1/stats` 查询版本。评分工具在每条结果中记录引擎版本。

### 修复与验证

- 修复内部版多工具结果错配。按 `tool_call_id` 配对乱序回填，未知、重复或缺失的结果在排队或开始 SSE 之前返回 HTTP 400。
- 提供 Rust 回归测试、模拟工具往返测试、中文开发任务评分和 Windows 持续集成。
- 附带 INT6 专家解包验证、Q6_K 转码和更大模型的内存估算工具。完整推理实测覆盖到 35B-A3B。

### 致谢

感谢 [1314521gjy/engine-tuning-kit](https://github.com/1314521gjy/engine-tuning-kit) 的调优方法和 [nihilityer/niq](https://github.com/nihilityer/niq) 的特化引擎与 INT6 专家权重实验。计算后端由 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/tree/b13132) 提供。
