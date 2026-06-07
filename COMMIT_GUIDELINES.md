# Git 提交规范

- 仅用户要求时提交
- 小粒度 commit，一条逻辑一个 commit
- message 用通俗中文，说明「为什么」
- Python 模块注释见 [`PROJECT_PRINCIPLES.md`](PROJECT_PRINCIPLES.md) §7

## Cursor 协作文件（仅本地）

以下路径**长期不入 Git、不 push 到 GitHub**（根目录 `.gitignore` 已忽略）：

| 路径 | 用途 |
|------|------|
| `.cursor/` | Cursor rules、hooks、协作者/贡献者说明等 |
| `CURSOR_START.md` | 新对话入口、阶段命令、当前焦点 |
| `AGENTS.md`、`.cursorrules`、`.cursorignore` | Agent / 编辑器级协作配置 |

提交前用 `git status` 确认无上述文件。若误暂存：`git restore --staged <path>`。换机请自行备份，不依赖远端仓库。

示例：

```
工位A：添加 NEU 数据集 VOC 转 YOLO 脚本

方便本机校验和线上训练共用同一套 data.yaml。
```
