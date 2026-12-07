# 新增自定义游戏指南

<p><a href="CUSTOM_GAME_GUIDE.md">English</a> · <strong>简体中文</strong></p>

Lumine 2 对许多训练中从未见过的 3D PC 游戏具备零样本泛化能力。接入一款新游戏无需重新训练，只需准备一个游戏提示词文件并确认几项系统/游戏设置。

---

## 1. 创建游戏提示词文件

从 [`client/prompts/games/`](../client/prompts/games/) 复制一份与游戏界面语言一致的内置模板：

- **中文界面**（推荐搭配 [`Lumine2`](https://huggingface.co/LumineResearch/Lumine2)）：复制 `cyberpunk_2077_cn.txt` 为 `client/prompts/games/<游戏名>_cn.txt`。
- **英文界面**（推荐搭配 [`Lumine2-EN`](https://huggingface.co/LumineResearch/Lumine2-EN)）：复制 `cyberpunk_2077_en.txt` 为 `client/prompts/games/<游戏名>_en.txt`。

> [!NOTE]
> 以 `_en` 结尾的文件名会自动匹配 `client/prompts/modes/` 中的英文模式模板。请保持模板前半部分（**输出格式**、**指令说明**、**合法按键列表**、**按键约束**）不变，以免影响动作解析器。

### 只需修改游戏专属段落

1. **`**当前游戏**` / `**Current game**`**：填写准确的游戏名称。
2. **`**当前游戏基础按键**` / `**Basic controls for the current game**`**：按类别（移动、战斗、交互、菜单）列出该游戏的实际操作键位。
   - **必须严格使用 85 键词表中的标准按键名**：
     - 数字键写 `Zero`、`One`、`Two` ... `Nine`（**不要**写 `0`、`1`、`2`）。
     - 鼠标按键写 `LB`、`RB`、`MB`（**不要**写 `LMB`、`RMB`、`MMB`）。
     - 滚轮写 `wheel>0`（向上滚）/ `wheel<0`（向下滚）。
   - 与游戏内实际键位保持一致；不希望模型触发的键（例如读档键、控制台键）建议不要写入提示词。
3. **可选的简短机制提示**：用 3–6 条简明要点补充该游戏特有的任务标记、HUD 含义或核心机制（尽量精炼，避免占用过多上下文预算）。

---

## 2. 在 `client/config.json` 中登记默认配置（可选）

除了通过命令行传 `--game`、`--process-name`、`--instruction`，也可以在 [`client/config.json`](../client/config.json) 的 `games` 下保存每个游戏的默认项：

```json
{
  "games": {
    "my_game_cn": {
      "process_name": "MyGame.exe",
      "instruction": "跟随任务指引推进主线剧情",
      "handoff_release_keys": ["W", "A", "S", "D"]
    }
  }
}
```

### 写好 `instruction`（当前目标）的要点

- **目标清晰且指向推进**：例如「跟随屏幕任务标记推进主线剧情」，比模糊指令（如「随便玩玩」）稳定得多。
- **语言保持一致**：中文界面 + `_cn` 提示词 + 中文指令搭配 `Lumine2`；英文界面 + `_en` 提示词 + 英文指令搭配 `Lumine2-EN`。
- **保持简短**：控制在 1–2 句话描述当前阶段目标即可，不要在 `--instruction` 里塞入大段攻略文本。

---

## 3. Windows 与游戏内设置清单（关键）

启动 Client 前，请逐项确认：

| 设置项 | 推荐值 | 原因 |
|---|---|---|
| **游戏分辨率** | `1920×1080`（1080p） | 与训练采样比例及下采样至 720p 的界面缩放一致 |
| **窗口模式** | 无边框窗口（Borderless）或全屏 | 保证画面捕获干净且前台窗口聚焦检测稳定 |
| **Windows 显示缩放** | `100%` | 避免捕获画面与鼠标坐标错位 |
| **Windows 指针速度** | 默认值（中间档） | 匹配相对位移 `dx`/`dy` 标定 |
| **增强指针精度** | **关闭（OFF）** | 基于速度的鼠标加速会导致 GUI 严重过冲和视角乱晃 |
| **游戏内鼠标灵敏度** | 默认值（勿开启反向 Y 轴） | 保证镜头转动幅度校准准确 |
| **游戏内界面语言** | 中文或英文 | 匹配 Lumine 2 的训练与推理语言 |

> [!TIP]
> **第一人称 / 锁准星视角游戏（FPS / TPS）：** 如果发现镜头转动过快或过慢，请微调**游戏内鼠标灵敏度**，不要改动 Windows 系统指针速度，并再次确认已关闭“增强指针精度”。

---

## 4. 启动与快速排障

先启动 Server，进入游戏可操作画面后，在 `client/` 目录运行一段短测试（例如 200 步）：

```powershell
$env:MODEL_API_URL="http://127.0.0.1:8000/v1/chat/completions"
.\.venv\Scripts\python.exe run.py `
  --game "my_game_cn" `
  --process-name "MyGame.exe" `
  --instruction "跟随任务指引推进主线剧情" `
  --start-delay 5 `
  --max-steps 200 `
  --execution-data-path "execution_data/my_game_test1.jsonl"
```

随时按 **Ctrl+F12**（全局热键）或在终端按 **Ctrl+C** 立即停止。

### 查看执行日志排障

跑完 200 步后检查 `client/execution_data/my_game_test1.jsonl`：

- **`inference_latency_ms`**：常规动作步应保持在 `200 ms` 以内；若偏高，可对照[硬件支持矩阵](../README.zh-CN.md#hardware-matrix)或考虑开启[自适应移动续接](../client/docs/CONFIGURATION.zh-CN.md#adaptive-handoff)。
- **`thought`**：确认模型是否正确读懂了 HUD 和任务目标；若误解了某个机制或键位，微调提示词里的按键/机制说明即可。
- **`action_status` / `error`**：出现 `invalid_action` 通常是因为提示词里的键名不规范（检查 `One`–`Nine`、`LB`/`RB`/`MB`）；出现聚焦/捕获异常请核对 `--process-name` 进程名或改用无边框窗口模式。
