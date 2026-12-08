<h1 align="center">配置附录</h1>

<p align="center"><a href="CONFIGURATION.md">English</a> · <strong>简体中文</strong> · <a href="INSTALL.zh-CN.md">返回安装指南</a></p>

<!-- 由 `python -m sash.config --lang zh-CN > docs/CONFIGURATION.zh-CN.md` 生成；请修改 sash/config.py。 -->

本页是[安装指南](INSTALL.zh-CN.md)的参数附录，A–I 章按主题列出运行时环境变量，第 J 章集中列出命令行参数。

[阅读约定](#conventions) · [J. 命令行参数](#command-line) · [模型下载设置](INSTALL.zh-CN.md#step-3)

<table align="center">
  <tr>
    <td width="33%" align="center">
      <p align="center"><a href="#model"><strong>A. 模型与容量</strong></a></p>
    </td>
    <td width="33%" align="center">
      <p align="center"><a href="#context"><strong>B. 上下文与思考历史</strong></a></p>
    </td>
    <td width="33%" align="center">
      <p align="center"><a href="#sampling"><strong>C. 采样</strong></a></p>
    </td>
  </tr>
  <tr>
    <td width="33%" align="center">
      <p align="center"><a href="#mtp"><strong>D. 推测解码（MTP）</strong></a></p>
    </td>
    <td width="33%" align="center">
      <p align="center"><a href="#action"><strong>E. 动作语法与校验</strong></a></p>
    </td>
    <td width="33%" align="center">
      <p align="center"><a href="#server"><strong>F. 服务限制与资源</strong></a></p>
    </td>
  </tr>
  <tr>
    <td width="33%" align="center">
      <p align="center"><a href="#hardware"><strong>G. KV 缓存与计算后端</strong></a></p>
    </td>
    <td width="33%" align="center">
      <p align="center"><a href="#parallel"><strong>H. 双卡张量并行（TP2）</strong></a></p>
    </td>
    <td width="33%" align="center">
      <p align="center"><a href="#diagnostics"><strong>I. 诊断与审计</strong></a></p>
    </td>
  </tr>
</table>

<a id="conventions"></a>

## 阅读约定

**范围与设置方式**

环境变量定义在 [sash/config.py](../sash/config.py)，命令行选项定义在 [sash/server.py](../sash/server.py)；中英文共用同一组参数和默认值。
对于有对应环境变量的 `python -m sash.server` 命令行选项，显式传入的选项会覆盖该环境变量提供的默认值。
安装后可在 `server/` 目录执行以下命令；两种模式的完整命令见[启动示例](#startup-examples)：

```bash
MODEL_PATH=/path/to/local/model MAX_LEN=131072 bash start.sh --port 8000
```

**如何阅读参数表**

- **类型**：`path` 为路径，`int` 为整数，`float` 为浮点数，`str` 为字符串；`bool` 为布尔值，`1` 启用、`0` 禁用。
- **默认值 `—`**：没有固定默认值，可能需要手动提供，也可能在启动时根据硬件或运行模式确定，具体见该行说明。
- **常用与高级**：每章先列常用参数，再列调优或调试参数。高级参数通常保留默认值；诊断章节的参数均为高级开关。

<a id="model"></a>

## A. 模型与容量

查询模型检查点位置、KV 缓存容量，以及微调时的上下文长度。

### 常用参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">MODEL_<wbr>PATH</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">path</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">—</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">本地模型检查点目录，包含 config.json、safetensors 权重和分词器。启动服务时必须提供。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">MAX_<wbr>LEN</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">131072</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">KV 缓存容量，以 token 数计。</td>
    </tr>
  </tbody>
</table>

### 高级参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">TRAIN_<wbr>LEN</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">131072</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">模型微调时的上下文长度；在此长度以内，RoPE 位置编码处于训练分布范围内。 <em>（高级）</em></td>
    </tr>
  </tbody>
</table>

<a id="context"></a>

## B. 上下文与思考历史

控制动作帧窗口、保留的思考轮数和缓存整理。这里的帧数窗口与 MAX_LEN 的 token 容量是不同的限制。

### 常用参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">ACTION_<wbr>WINDOW_<wbr>FRAMES</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">—</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">上下文中保留的帧数，包含当前帧。对应 --action-window-frames 的默认值：推理模式为 120，--no-reasoning 模式为 135。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">REASONING_<wbr>HISTORY_<wbr>ROUNDS</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">15</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">推理前缀中保留的思考轮数，对应 --reasoning-history-rounds 的默认值。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">FORCE_<wbr>THINKING_<wbr>STEPS</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">120</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">推理模式下，若前 N-1 轮均未思考，则在第 N 轮强制思考。对应 --force-thinking-steps 的默认值；与 ACTION_<wbr>WINDOW_<wbr>FRAMES 相等时，动作窗口按锯齿式增长并重置，无需滑动。小于等于 0 时禁用。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">ASYNC_<wbr>CONTEXT_<wbr>COMPACT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">推理模式下，在响应发送后执行上下文压缩、动作窗口滑动和 MTP 缓存裁剪。</td>
    </tr>
  </tbody>
</table>

### 高级参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">REASONING_<wbr>REFRESH_<wbr>EVERY</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">推理模式下，每产生 N 次思考就清空所有缓存并重建推理前缀；0 表示禁用。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">VISION_<wbr>FEATURE_<wbr>CACHE</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">跨轮次缓存预处理后的图像帧和视觉 Transformer（ViT）特征。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">VISION_<wbr>CACHE_<wbr>MAX_<wbr>ENTRIES</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">32</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">VISION_<wbr>FEATURE_<wbr>CACHE 最多保留的帧数。 <em>（高级）</em></td>
    </tr>
  </tbody>
</table>

<a id="sampling"></a>

## C. 采样

分别设置目标模型生成思考和动作时的温度与 top-p，可以尝试自行调节以在具体游戏中获得更好的效果；草稿提议温度见 [MTP](#mtp) 章节。

### 常用参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">REASONING_<wbr>TEMPERATURE</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">float</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1.0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">目标模型生成思考内容时的采样温度。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">REASONING_<wbr>TOP_<wbr>P</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">float</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0.95</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">目标模型生成思考内容时的 top-p 采样阈值，取值范围为 (0, 1]。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">ACTION_<wbr>TEMPERATURE</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">float</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1.0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">目标模型生成动作时的采样温度。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">ACTION_<wbr>TOP_<wbr>P</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">float</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0.99</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">目标模型生成动作时的 top-p 阈值，取值范围为 (0, 1]。ACTION_<wbr>GRAMMAR=1 时，使用驻留寄存器的稀疏内核，仅处理符合语法的 token；此项与 REASONING_<wbr>TOP_<wbr>P 均为 1.0 时，走无需排序的快速路径。</td>
    </tr>
  </tbody>
</table>

### 高级参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">PHASE_<wbr>TOP_<wbr>P_<wbr>IMPL</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">str</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">auto</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">Top-p 计算内核，可选 auto、torch、segmented 或 bf16_<wbr>histogram。 <em>（高级）</em></td>
    </tr>
  </tbody>
</table>

<a id="mtp"></a>

## D. 推测解码（MTP）

查询草稿词表、提议温度、草稿跳数和 MTP 缓存管理参数。

### 常用参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">DRAFT_<wbr>VOCAB</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">path</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">sash/<wbr>assets/<wbr>draft_<wbr>vocab.json</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">MTP 草稿头使用的候选词表；设为 0、none 或 off 时使用完整词表。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">REASONING_<wbr>DRAFT_<wbr>VOCAB</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">path</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">sash/<wbr>assets/<wbr>reason_<wbr>draft_<wbr>vocab.json</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">生成思考内容时使用的草稿候选词表；文件不存在时跳过。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">PHASE_<wbr>ADAPTIVE_<wbr>DRAFT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">根据当前阶段，在动作与思考的草稿候选词表之间切换。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">MTP_<wbr>REASONING_<wbr>TEMPERATURE</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">float</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0.75</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">生成思考内容时，草稿提议分布的采样温度。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">MTP_<wbr>ACTION_<wbr>TEMPERATURE</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">float</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1.0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">生成动作时，草稿提议分布的采样温度。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">MTP_<wbr>REASONING_<wbr>HOPS</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">2</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">生成思考内容时，每个解码步骤的草稿跳数，可设为 2 或 3。</td>
    </tr>
  </tbody>
</table>

### 高级参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">MTP_<wbr>ROLLBACK</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">回滚 MTP 缓存，移除依赖已被拒绝草稿的缓存条目。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">MTP_<wbr>LOCAL_<wbr>PREFILL</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">使用提示序列末尾的 MTP_<wbr>LOCAL_<wbr>MAX_<wbr>CHUNK 个 token 预填充 MTP 缓存。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">MTP_<wbr>LOCAL_<wbr>MAX_<wbr>CHUNK</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1024</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">MTP_<wbr>LOCAL_<wbr>PREFILL 的窗口大小，以 token 数计。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">MTP_<wbr>KV_<wbr>LEN</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">16384</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">MTP 草稿缓存的条目容量。 <em>（高级）</em></td>
    </tr>
  </tbody>
</table>

<a id="action"></a>

## E. 动作语法与校验

控制生成过程中的动作语法约束，以及回复格式不合法时的重试。

### 常用参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">ACTION_<wbr>GRAMMAR</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">使用 GPU 上的语法约束限制动作块的生成。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">ACTION_<wbr>FORMAT_<wbr>GUARD</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">校验每条回复的思考和动作格式，格式不合法时重试。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">MAX_<wbr>DECODE_<wbr>RETRIES</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">8</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">ACTION_<wbr>FORMAT_<wbr>GUARD 每轮允许的最大重试次数。</td>
    </tr>
  </tbody>
</table>

### 高级参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">GRAMMAR_<wbr>SPARSE_<wbr>HEAD</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">在动作块内仅计算符合语法的 token 的 logits。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">MTP_<wbr>ACTION_<wbr>GRAMMAR</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">对草稿提议同样施加动作语法约束。 <em>（高级）</em></td>
    </tr>
  </tbody>
</table>

<a id="server"></a>

## F. 服务限制与资源

设置请求输出上限、图像回传权限、CPU 线程数和启动预热。监听地址、端口及会话选项见[命令行参数](#command-line)。

### 常用参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">SERVER_<wbr>MAX_<wbr>OUTPUT_<wbr>TOKENS</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">对每个请求的 max_<wbr>tokens 施加统一上限；0 表示不启用此上限。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">ALLOW_<wbr>CONTEXT_<wbr>IMAGE_<wbr>ECHO</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">允许 include_<wbr>reasoning_<wbr>context_<wbr>images 返回 Base64 编码的原始图像帧。</td>
    </tr>
  </tbody>
</table>

### 高级参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">OMP_<wbr>NUM_<wbr>THREADS</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">8</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">PyTorch 和图像处理库使用的 CPU 线程数。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">SKIP_<wbr>ENGINE_<wbr>WARMUP</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">跳过启动时的 Triton 预热；最初的请求将触发即时编译（JIT）。 <em>（高级）</em></td>
    </tr>
  </tbody>
</table>

<a id="hardware"></a>

## G. KV 缓存与计算后端

选择 KV 缓存精度、注意力后端，以及特定 GPU 架构的计算内核开关。

### 常用参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">KV_<wbr>CACHE_<wbr>DTYPE</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">fp8</code> | <code style="white-space: normal; overflow-wrap: anywhere;">bf16</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">fp8</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">注意力层 KV 缓存的数据类型。fp8 使用对应架构的 FP8 布局（SM120 等 GPU 使用分页布局，SM90 使用连续布局）；bf16 在所有 GPU 上使用连续 BF16 键值缓存，精度更高、KV 显存占用加倍，并使用 FlashAttention 解码。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">ATTENTION_<wbr>BACKEND</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">fa2</code> | <code style="white-space: normal; overflow-wrap: anywhere;">fa3</code> | <code style="white-space: normal; overflow-wrap: anywhere;">portable</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">—</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">预填充注意力后端，可选 fa3（Hopper）、fa2 或 portable（PyTorch SDPA /<wbr> Triton）。默认在 ROCm 上使用 portable，在 SM90 上使用 fa3，在其他 GPU 上使用 fa2（未安装 flash-attn 时回退为 portable）。</td>
    </tr>
  </tbody>
</table>

### 高级参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">SM90_<wbr>FA3_<wbr>KV</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">在 SM90 上使用连续 FP8 KV 缓存，并通过 FA3 执行预填充。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">SM90_<wbr>FP8_<wbr>NSPLIT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">—</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">SM90 上 FP8 解码注意力的 split-KV 分块数，默认根据 SM 数量确定。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">FUSED_<wbr>DECODE_<wbr>NSPLIT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">32</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">非 SM90 架构上，融合 T=4 解码注意力的分块数。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">UNIFIED_<wbr>DECODE_<wbr>GRAPH</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">—</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">每个推测解码步骤使用单个 CUDA 图；SM90 默认启用。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">FUSED_<wbr>FP8_<wbr>DECODE</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">—</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">使用 FP8×FP8 解码主干，并融合 Split-K 后处理；SM90 默认启用。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">VIT_<wbr>FP8_<wbr>OPT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">—</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">使用 FP8 ViT 模块；SM90 默认启用。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">GDN_<wbr>PREFILL_<wbr>GVA</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">在 GatedDeltaNet（GDN）预填充阶段启用按 value 分组的预处理。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">PREFILL_<wbr>CHUNK</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">2048</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">单次预填充块的最大 token 数（默认 2048；8 GB 显存 GPU 可设为 1024，减少约 120–160 MiB 峰值激活显存且不影响单帧速度）。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">PINNED_<wbr>EMBED_<wbr>OFFLOAD</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">将 embed_<wbr>tokens 驻留在零拷贝锁页主机内存中（通过 cudaHostGetDevicePointer），可节省约 2 GB 显存且兼容 CUDA Graph。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">W4_<wbr>MLP</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">off</code> | <code style="white-space: normal; overflow-wrap: anywhere;">qqq</code> | <code style="white-space: normal; overflow-wrap: anywhere;">fp8_<wbr>f16</code> | <code style="white-space: normal; overflow-wrap: anywhere;">fp8_<wbr>f32</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">off</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">将 Transformer MLP 权重（gate/<wbr>up/<wbr>down）量化为 4-bit group-128，解码走 W4A16、预填充走 W4A8（可选 off、qqq、fp8_<wbr>f16、fp8_<wbr>f32）。推荐使用 qqq 并配合 W4_<wbr>CALIB_<wbr>PATH。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">W4_<wbr>CALIB_<wbr>PATH</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">str</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;"></code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">可选的 W4_<wbr>MLP 校准或预打包 GPTQ 文件（.pt），缩放因子直接吸收进 norm2 与 up_<wbr>proj，零运行时开销。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">W4_<wbr>MLP_<wbr>SKIP_<wbr>LAYERS</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">str</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1,7,9,11</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">启用 W4_<wbr>MLP 时保留为 FP8 的 Transformer 层索引（逗号分隔，默认 &#x27;1,7,9,11&#x27;）；设为 &#x27;&#x27; 或 &#x27;none&#x27; 表示全部 32 层均使用 W4（0-skip）。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">W4_<wbr>LM_<wbr>HEAD</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">将 lm_<wbr>head 量化为 4-bit group-128（在 8 GB GPU 上额外节省约 500 MB 显存；需配合 PHASE_<wbr>ADAPTIVE_<wbr>DRAFT=0、MTP_<wbr>ACTION_<wbr>GRAMMAR=0、GRAMMAR_<wbr>SPARSE_<wbr>HEAD=0）。 <em>（高级）</em></td>
    </tr>
  </tbody>
</table>

<a id="parallel"></a>

## H. 双卡张量并行（TP2）

设置 GPU 数量、双卡组合及并行执行选项。TP_RANK 由运行时设置，请勿手动修改。

### 常用参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">TP_<wbr>SIZE</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">使用 1 张或 2 张 GPU。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">TP2_<wbr>ALLOW_<wbr>ANY_<wbr>PAIR</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">允许任意支持 GPU 对等访问的双卡组合（如 NVSwitch SXM5），不局限于 NVLink 桥接的 NV12 组合。</td>
    </tr>
  </tbody>
</table>

### 高级参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">TP2_<wbr>ALLOW_<wbr>PCIE_<wbr>NV12_<wbr>PAIR</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">允许拓扑报告为 NV12 的 PCIe 双卡组合。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">TP2_<wbr>SHARD_<wbr>VIT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">将 ViT 分片到两张 GPU 上运行。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">TP2_<wbr>P2P_<wbr>STRICT_<wbr>FENCE</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">—</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">在 TP2 all-reduce 中使用系统作用域的内存栅栏；默认在 shm 下启用，在 p2p 下禁用。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">TP2_<wbr>TRANSPORT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">auto</code> | <code style="white-space: normal; overflow-wrap: anywhere;">p2p</code> | <code style="white-space: normal; overflow-wrap: anywhere;">shm</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">auto</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">TP2 通信传输后端：auto（支持时使用 NVLink/<wbr>CUDA P2P，否则使用零拷贝映射主机共享内存）、p2p 或 shm。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">TP_<wbr>RANK</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">int</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">由运行时为 Rank-1 工作进程设置，请勿手动设置。 <em>（高级）</em></td>
    </tr>
  </tbody>
</table>

<a id="diagnostics"></a>

## I. 诊断与审计

用于检查预热后编译、推测解码和视觉缓存正确性的高级诊断开关。

### 高级参数

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="26%" align="left" scope="col">参数</th>
      <th width="10%" align="left" scope="col">类型</th>
      <th width="18%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">STRICT_<wbr>NO_<wbr>POST_<wbr>WARMUP_<wbr>JIT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">预热完成后，若再次发生 Triton 编译则抛出异常。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">SPEC_<wbr>DIAG</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">记录推测解码每一跳的诊断信息。 <em>（高级）</em></td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">VISION_<wbr>CACHE_<wbr>AUDIT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">bool</td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">每次 VISION_<wbr>FEATURE_<wbr>CACHE 命中时，重新运行一次不使用缓存的 ViT 计算以核对结果。 <em>（高级）</em></td>
    </tr>
  </tbody>
</table>

<a id="command-line"></a>

## J. 命令行参数

以下选项用于 `python -m sash.server`，也可传给 `bash start.sh`。以下示例均通过 `start.sh` 启动。

<a id="startup-examples"></a>

### 使用 start.sh 启动

以下命令在已完成安装的 `server/` 目录执行，模型路径会从安装时保存的设置读取。采样、模式与窗口参数统一写在 `bash start.sh` 后；修改后重启服务。示例使用默认值，可省略不需要调整的参数。显式采样参数优先于对应环境变量。

**Reasoning：思考与动作分别采样**

```bash
bash start.sh --reasoning \
  --reasoning-temperature 1.0 --reasoning-top-p 0.95 \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 120 --reasoning-history-rounds 15 \
  --force-thinking-steps 120 --idle-reset-secs 3600
```

示例保留 15 轮思考历史、最多 120 帧近期历史。`--force-thinking-steps 120` 在连续 119 轮未思考后强制下一轮思考；思考或会话重置后重新计数。设为 `-1` 只关闭周期性强制思考，模型仍可自行选择思考。

**Instant：仅动作模式**

```bash
bash start.sh --no-reasoning \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 135 --idle-reset-secs 3600
```

只生成动作，使用动作采样参数；保留最近 135 帧，旧帧滑动移除。思考采样参数在此模式下不参与生成。

`--action-window-frames` 是上下文中的帧数上限（含当前帧），不是游戏测试总轮数；总轮数由 Client 的 `--max-steps` 控制。Instant 不接受 `--force-thinking-steps` 或 `--reasoning-history-rounds`。

**更换端口或模型**：在上述命令末尾添加 `--port 8002`，并让 Client 的 API 地址使用同一端口。需要临时覆盖模型路径或上下文容量时：

```bash
MODEL_PATH=/path/to/model MAX_LEN=32768 \
bash start.sh --port 8002 --idle-reset-secs 3600
```

### 参数列表

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="30%" align="left" scope="col">参数</th>
      <th width="24%" align="left" scope="col">默认值</th>
      <th width="46%" align="left" scope="col">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--reasoning-temperature FLOAT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1.0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">思考采样温度，必须为有限正数。覆盖 REASONING_<wbr>TEMPERATURE。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--reasoning-top-p FLOAT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0.95</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">思考 top-p，范围为 (0, 1]。覆盖 REASONING_<wbr>TOP_<wbr>P。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--action-temperature FLOAT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">1.0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">动作采样温度，必须为有限正数。覆盖 ACTION_<wbr>TEMPERATURE。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--action-top-p FLOAT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0.99</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">动作 top-p，范围为 (0, 1]。覆盖 ACTION_<wbr>TOP_<wbr>P。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--reasoning /<wbr> --no-reasoning</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--reasoning</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">选择 Reasoning（思考与思考历史）或 Instant（仅动作）；见上方启动示例。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--action-window-frames N</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">120 /<wbr> 135</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">保留的帧数，包含当前帧。优先读取 ACTION_<wbr>WINDOW_<wbr>FRAMES；未设置时，思考模式为 120，纯动作模式为 135。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--reasoning-history-rounds N</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">REASONING_<wbr>HISTORY_<wbr>ROUNDS (15)</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">受保护前缀中保留的思考轮数；0 表示不保留。仅用于思考模式。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--force-thinking-steps N</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">FORCE_<wbr>THINKING_<wbr>STEPS (120)</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">前 N-1 轮均未思考时，在第 N 轮强制思考。思考或会话重置后重新计数；1 表示每轮强制思考，&lt;= 0 表示禁用。仅用于思考模式。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--host</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">0.0.0.0</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">监听地址。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--port</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">8000</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">监听端口。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--log-file PATH</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">server.jsonl</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">结构化 JSONL 日志路径，以追加方式写入。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--idle-reset-secs S</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">10</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">空闲 S 秒后重置会话；&lt;= 0 表示禁用空闲重置。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--stateless</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">off</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">每次请求前重置会话，需要同时使用 --no-reasoning。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--kv-window N</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">MAX_<wbr>LEN (131072)</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">KV token 窗口；超过限制时移除最早的轮次。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--run-note TEXT</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">&quot;&quot;</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">写入启动日志的自定义标签。</td>
    </tr>
    <tr>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--help /<wbr> -h</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">—</code></td>
      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">显示命令行帮助并退出。</td>
    </tr>
  </tbody>
</table>
