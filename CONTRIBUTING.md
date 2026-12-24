# 开发与发版

从 1.0.0 起，每次合入 `main` 的独立变更对应一个版本。一个分支里的多次修订共用同一条记录。准备好交付的版本再打标签并创建 GitHub Release。已发布的标签和历史记录保留原样。

## 选择版本号

采用 [语义化版本](https://semver.org/lang/zh-CN/)。兼容性覆盖 README 中公开的命令行参数、环境变量、启动脚本和本机 HTTP 接口。

| 变更 | 命令参数 | 从 1.0.0 升级到 |
| --- | --- | --- |
| 兼容的修复、性能调优、文档或构建改进 | `patch` | 1.0.1 |
| 向后兼容的新功能或新增模型支持 | `minor` | 1.1.0 |
| 破坏已有接口或启动方式的变更 | `major` | 2.0.0 |

## 一次变更

1. 以最新的 `main` 建立 `fix/主题`、`feat/主题` 或 `docs/主题` 分支。提交标题概括用途，例如 `fix(agent): 校验工具回填编号`。
2. 在项目根目录用 Python 3.11 或更高版本执行一次升级命令。将示例中的摘要换成本次变更对使用者的影响。

   ```powershell
   python -I -X utf8 tools/version.py bump patch "修复工具回填编号缺失时的错误提示。"
   ```

   命令会同步更新 Cargo.toml、Cargo.lock、README 标题和 CHANGELOG 的日期与条目。把同一变更的其余说明补入该版本。若其他分支先合入，先同步主分支，再基于新版本调整记录。
3. 执行下列检查。使用与 CI 相同的 Rust 1.96.0 MSVC 工具链可复现实机构建。

   ```powershell
   git fetch origin main
   python -I -X utf8 tools/version.py check --base origin/main
   cargo fmt --check
   cargo clippy --locked --release --all-targets -- -D warnings
   cargo test --locked --release
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
   python -I -X utf8 tools/version.py check --exe .\q4-4070.exe
   python -I -X utf8 -m compileall -q tools
   ```

4. 修改推理、模板、工具、采样或加载流程时，用涉及的入口启动服务，按 [验收步骤](README.md#验收) 跑实机测试。报告硬件、引擎版本、模型、上下文、批次、KV、投机设置和结果。速度对照要标明输出长度、预热、缓存状态和重复次数。
5. 检查 `git diff --cached --check` 和 `git diff --cached --stat`，提交源码和文档。模型、私有目录、凭据、运行库、构建产物和请求日志保留在本机。通过 Pull Request 说明改动和验证结果，待 Windows CI 通过后合并。建议使用 Squash and merge。

## 正式发布

从已通过 CI 的干净 `main` 工作区发布。先确认 `git status` 和 `git log -1`，完成对应入口的实机回归。下面命令从 Cargo 读取版本并生成带注释的标签。

```powershell
git switch main
git pull --ff-only
$version = (cargo metadata --locked --no-deps --format-version 1 | ConvertFrom-Json).packages[0].version
$tag = "v$version"
python -I -X utf8 tools/version.py check --tag $tag --exe .\q4-4070.exe
if ($LASTEXITCODE) { throw 'Version check failed' }
git tag -a $tag -m "Q4-4070 $tag"
if ($LASTEXITCODE) { throw 'Tag creation failed' }
git push origin "refs/tags/$tag"
```

在 [Windows CI](https://github.com/ap1529921128-design/Q4-4070/actions/workflows/ci.yml) 确认该标签的构建通过，再用 GitHub CLI 从同一条变更记录创建发布说明。以下命令使用 PowerShell 7。

```powershell
$notes = Join-Path $env:TEMP "q4-4070-$tag.md"
python -I -X utf8 tools/version.py notes | Set-Content -Encoding utf8NoBOM -LiteralPath $notes
if ($LASTEXITCODE) { throw 'Release notes failed' }
gh release create $tag --verify-tag --title "Q4-4070 $tag" --notes-file $notes
gh release view $tag --json tagName,url,isDraft,isPrerelease
```

核对标签指向的提交、Release 正文和源码压缩包。在新目录中解压并复跑版本校验和构建。发布后发现的问题按新版本修复。
