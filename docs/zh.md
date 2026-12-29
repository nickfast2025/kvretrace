# KV Retrace 追踪批量和缓存变化如何影响选词

[English](../README.md) · [实验说明](method.md) · [输入格式与持续集成](traces.md)

## 一个缓存值能改变后面的输出吗？

用 Python 3.11 及以上版本运行下面的命令。查看 32 道实测题无需模型和显卡。

```sh
git clone https://github.com/nickfast2025/kvretrace.git
cd kvretrace
python -m pip install .
kvretrace causal --html causal.html --json causal.json
```

打开 `causal.html`，点右上角的中文，默认显示 Qwen3-8B 水壶题。三个按钮对应不同的比较。

![单值替换报告中，原始批量在第 31 步分歧，反向替换后到第 52 步才偏离四行基线](causal-zh.png)

| 选项 | 改动 | 实测结果 |
| --- | --- | --- |
| 只改批量 | 同一提示单行运行和复制成四行运行 | 第 31 步单行选 `###`，四行首行选 `##` |
| 正向替换 | 固定单行，换入四行的历史值 | 换入全部历史仍选 `###`。只换一个 V 值却改选 `##`，两次都匹配四行的 112 个词元 |
| 反向替换 | 固定四行，把第一行的同一位置换成单行的值 | 干预当步原始分数指纹一致。连续 21 步选词相同，第 52 步才从 ` and` 变为 ` (` |

这是一个经过搜索和对照复验的例子。替换的值留在缓存中，后续步骤仍可读取。实验未评价答案对错。若只需定位批量变化后最早出现差异的层，可先用下方的 `batch`。只访问服务接口时用 `inspect`。

### 用自己的本地模型复验

```sh
python -m pip install ".[hf]"
kvretrace causal --model ./Qwen3-0.6B --prompt "Explain why warm bread smells different from cold bread in several paragraphs." --steps 112 --device cuda --html local-edit.html --json local-edit.json
```

将路径换成本地全注意力 Qwen3 或 Llama 的 safetensors 目录。固定比较一行与四行，在首次分歧前尝试替换历史 KV。未命中只说明有限搜索没有复现单值影响。不同环境下分歧位置可能变化，甚至完全一致。默认省略输入和词元文字，输出仍含部分词元 ID，分享前请检查。需要显示文字时加 `--include-text`。

已有 P3.2 的 32 题 ZIP 可用 `kvretrace causal --archive result.zip --delay repeat.json --html replay.html`。只提供主包时，原始反向延迟不会标成已复验。[输入约定、对照方法与边界](causal.md)

## 暂时降低历史 KV 精度后再恢复

**旧 KV 已经恢复，模型为什么过了几十步才改口？**

我们用 Qwen3-0.6B 做了一次短时干预。前 12 个 token 正常生成，只在第 13、14 步读取经过 INT4 模拟量化的旧缓存。随后换回全部原始旧缓存，逐层确认旧位置的 K 和 V 数值相同。此时两步新写入的 KV 仍有偏差。

恢复后的前 47 个 token 完全相同。第 48 个才出现差异，一路选择了 `benefits`，另一路选择了 `importance`。把这两步新写入的 KV 也换成基线值，输出就与基线一致直到本次记录结束。

![缓存恢复后的候选分数变化](recovery.png)

图中展示两个分支在相同输入下，对整个词表给出的分数差绝对值的最大值。恢复后第一次测到 0.578，第 25 步升到 1.281，约为前者的 2.22 倍。到第 62 步，偏差回落到 0.500，但基线第一名只领先第二名 0.125，两条路径首次选出了不同的词。这个倍率只描述所选轨迹中的一次回升，不能推成固定放大倍数或准确率下降。

## 已有推理服务，怎样检查并发时的输出？

在自己有权测试的服务上使用 `kvretrace inspect`。将下面的地址、模型名称换成实际部署值。Xinference 使用已启动的模型 UID。第一条命令只估算请求量，第二条才会请求服务。

```sh
kvretrace inspect --endpoint http://localhost:9997/v1 --model my-model --prompt "描述自行车的五种用途" --concurrency 1,2,4 --dry-run
kvretrace inspect --endpoint http://localhost:9997/v1 --model my-model --prompt "描述自行车的五种用途" --concurrency 1,2,4 --html service.html --json service.json
```

每道题先单独请求两次。基线稳定后，分别发出 2 条和 4 条并发请求，最多合计 8 条。多个问题可用 `--prompts examples/inspect.ndjson` 替换 `--prompt`。仅当有预期字符串且双方正常结束时，才按去除首尾空白后的文本精确判分。

服务支持原生词元 ID 时可加 `--token-ids`。拿不到可信 ID 时只标出字符位置。使用文本补全接口时加 `--api completions`。默认导出文件省去输入、预期文本和回复正文，加 `--include-text` 才显示。需要认证时用 `--api-key-env` 指定密钥所在的环境变量名。

在 [Xinference 5.1.0 实测](inspect.md#xinference-integration-check)中，Qwen3-0.6B 回答同一道自行车用途题。4 并发时，64 词元上限只返回了前 300 个字符，所有回复都与串行基线一致。放宽到 512 词元并等到正常结束，两轮合计 8 条并发回复均从第 468 个字符开始变化。报告用“窗口内一致”标出截断时的匹配。精确匹配只检查预期字符串，算式和加粗标记也会影响匹配结果。

并发数和客户端同时等待的请求数都无法证明服务端实际计算批量。该报告只能说明服务表现，不能直接判断 Xavier 是否传错 KV、具体哪一层出错。定位内部变化可用下方本地探针做独立对照。[接口、返回码与限制](inspect.md)

### 可以在自己的 Xinference 上读到原生词元和层号吗？

有权限启动本机测试服务时，可按[本地探针说明](../experiments/xinference_native/README.md)启用 `--xi-trace-dir`。在已验证的 Qwen3 配置中，探针读取每次前向的实际行数、选中词元 ID，以及每层最新位置的 K、V 指纹。4 行的一个实测例子中，第 2 步第 2 层已有指纹差异，直到第 99 个词元才从 ` exped` 变为 ` long`。这只定位到首次观测点。

## 只改批量，模型从哪一步、哪一层开始不同？

在安装 KV Retrace 的环境执行 `kvretrace batch --html batch.html --json batch.json`。打开本地报告就能查看 14 道 Qwen3-8B 实测题，无需下载模型。先看第一题 **39 + 40**，再点批量按钮切换。

| 对照批量 | 首次可见的前向差异 | 四选一结果 |
| --- | --- | --- |
| 16 行参考与 15 行 | 第 3 步，第 3 层输入归一化输出有 20 个分量不同 | 79 → 89，由对变错 |
| 16 行参考与 2 行 | 第 2 步，第 2 层注意力输出投影前有 14 个分量不同 | 79 → 79，保持答对 |

点击步骤查看分数，展开下方明细看各观测点有多少分量不同。15 行时 79 和 89 对应的两个选项并列最高分，按较小词元 ID 选了 89。前两步只输入固定词元，没有给候选项评分。此次没有压缩旧 KV，首次看出差异的地方只能帮助定位，根因仍需对照验证。题目是定向挑选的，不能用这些比例估算整体错误率。

### 用自己的本地模型

```sh
python -m pip install ".[hf]"
kvretrace batch --model ./Qwen3-0.6B --prompt "法国的首都是" --reference 16 --widths 1,2,15,16 --steps 8 --html local.html --json local.json
```

将模型路径换成已有的全注意力 Qwen3 或 Llama 权重目录。两边复制同一份前缀，逐步比较第 0 行，首次选词不同、共同生成结束词元或达到步数上限时停止。16 对 16 可以检查同批量重复运行是否一致。本地探针每一步都在完整词表中选词，没有标准答案时不判正误。报告含明文输入和词元，分享前请检查。[诊断协议和输出字段](batch.md)

## 换成 FP32 后，恢复的是原来的回答吗？

我们用 Qwen3-8B 测了 128 条中英文提示。第 13、14 步分别在两组实验中读取模拟 INT4 或 INT8 量化后的旧缓存，随后恢复旧缓存，保留这两步新写入的 KV。从第 15 步起，只改变模型最后给候选词打分的精度，各条路径按自己选出的词继续生成，最晚到第 64 步。

有 106 条提示在两种位宽下都通过了恢复前的对齐检查。每条提示贡献两组比较，合计 212 组。

| 原始对照的输出头 | 恢复端的输出头 | 至少一个词元不同 |
| --- | --- | ---: |
| BF16 | BF16 | 105 / 212 |
| BF16 | FP32 | 122 / 212 |
| FP32 | BF16 | 109 / 212 |
| FP32 | FP32 | 82 / 212 |

**如果目标是复现已上线的 BF16 服务，就要固定原始对照。** 两边一起改用 FP32，分歧率下降 10.85 个百分点。只改恢复端，分歧率却上升了 8.02 个百分点。原因之一是即使没有碰过缓存，换输出头也改变了 53 条提示的基线输出。这个实验没有给答案判对错。

恢复后只检查前 8 个词元，会漏掉 105 次 BF16 分歧中的 75 次。即便第一、第二名的分差在分歧当步很小，前一步也可能毫无征兆。用受扰侧分差不超过 0.125 作探索性提示，当步命中 91/105 次，提前一步只命中 5/102 次。

安装后执行 `kvretrace panel --html panel.html --json panel.json`。打开报告，选择 `zh-explain-01` 的 INT4 记录。两边一起使用同一种输出头时都能保持一致，但只换一边，第 20 个词元就变了。可以用 `--window 32` 调整检查窗口，用 `--margin` 调整提示阈值，也可以用 `kvretrace panel run.ndjson` 导入自己的记录。

[实验设计、原始测量、输入格式与复跑命令](../experiments/qwen3_8b/README.md)

## 先离线看两条轨迹

使用 Python 3.11 或更高版本。安装后演示无需联网、显卡或模型权重。

```sh
git clone https://github.com/nickfast2025/kvretrace.git
cd kvretrace
python -m pip install .
kvretrace demo --html basil.html
kvretrace demo --case rainbow --html rainbow.html
```

用浏览器打开 HTML。第二条轨迹模拟 INT8，第 19 个恢复后词元才变化，基线前两名正好同分。两条都是为展示机制挑选的案例。若想用自己的模型实验，可按[复现步骤](method.md)运行本地探测。

## 检查自己的恢复逻辑

```sh
kvretrace audit examples/traces.ndjson --window 2 --json summary.json
kvretrace demo --study --window 8 --html study.html
```

第一条使用合成样例。测试自己的推理引擎时，请固定输入和解码设置，分别记录正常生成、重复正常生成、短暂干预后恢复这三次的输出 token ID，再标明恢复时点。按[输入格式](traces.md)整理后即可在本地分析，无需上传权重或请求内容。

- **推理引擎开发者**可以从 token ID 定位哪一步开始改词。要检查偏差是否留在干预期间新写入的 KV 中，还需记录新旧 KV 的数值偏差，并做替换对照。
- **测试和发布负责人**可以用 `--fail-on missed` 检查短窗口漏掉的分叉。要判断有没有由对变错的样本，需要提供两条路径的评分，再使用 `--fail-on loss`。解读结果前请检查基线是否稳定、哪些样本被排除了。

第二条命令汇总另一组 DeepSeek 实验。恢复时仍在生成且前文相同的 208 组记录里，49 组随后改词。只看恢复后 8 步会漏掉 34 组，看 32 步仍会漏掉 10 组。按严格末行及停止条件评分，一组由对变错，一组由错变对。前者在恢复后第 10 步才改词。不同模型复用了相同题目，实际验证窗口应根据自己的完整轨迹选择。

v0.1 主要诊断暂时降精度后的误差残留。实时探测支持本地全注意力 Qwen3 和 Llama 架构的 safetensors 检查点。DeepSeek 三模型数据来自先前的独立实验，暂不提供线上推理服务或实际多卡迁移的评测。
