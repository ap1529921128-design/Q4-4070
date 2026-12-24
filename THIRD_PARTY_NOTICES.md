# 第三方项目与许可

| 来源 | 本项目中的用途 | 上游许可 |
| --- | --- | --- |
| [1314521gjy/engine-tuning-kit](https://github.com/1314521gjy/engine-tuning-kit) | 显存分层、投机解码、KV 量化及对照实验方法 | [Apache-2.0](https://github.com/1314521gjy/engine-tuning-kit/blob/main/LICENSE) |
| [nihilityer/niq](https://github.com/nihilityer/niq) | 特化推理引擎设计与 INT6 专家布局参考，见 [CUDA 验证](tools/niq_expert.cu) 和 [转码工具](tools/niq_q6.py) | [MIT](https://github.com/nihilityer/niq/blob/main/LICENSE) |
| [ggml-org/llama.cpp b13132](https://github.com/ggml-org/llama.cpp/tree/756aea708a097e27c1aa437c4f1a2059c592ab8a) | [Rust 接口](src/native.rs) 对应此版本的 C ABI，程序在用户本机动态加载 CUDA 后端 | [MIT](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/LICENSE) |

Rust 依赖版本见 [Cargo.lock](Cargo.lock)，各依赖的许可可用 `cargo metadata --locked --format-version 1` 查询。模型、草稿、[INT6 权重](https://www.modelscope.cn/models/nihilityers/Qwen4-35B-A3B-int6)、CUDA 和 llama.cpp 运行库均由各自的发布方提供，下载入口见 [README](README.md)。上表中代码仓库的许可仅适用于各自涵盖的材料。

## niq 与 llama.cpp 的 MIT 声明

以下两项版权声明各自适用同一份 MIT 条款。

```text
MIT License

Copyright (c) 2026 nihilityer
Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
