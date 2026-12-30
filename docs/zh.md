# KV Retrace

**同一个模型，同一道题，关闭随机采样，为什么只改批量就可能改答案？**

[English](../README.md) · [实验说明](method.md) · [输入格式与持续集成](traces.md)

## 同时发出两条请求，为什么只有一条改口？

在 **Xinference + vLLM、Qwen3-8B** 的水壶题里，两条并发请求都在第 2 步第 1 层首次观测到 KV 差异。图中第一条请求在这一步与其他输入合计 2 行，直到第 64 个词元达到上限仍与串行基线一致。第二条合计 43 行，到**第 42 个词元**才偏离串行基线。

![两条请求都在第 2 步出现 KV 差异，只有第二条从第 42 个词元起变红](service-steps.png)

下划线标出首次观测到 KV 差异的位置，描边标出首次改选。绿色表示到这一步为止输出一致，红色表示到这一步为止输出已经不同。只有提供标准答案并正常结束，才单独判定精确匹配。图里的先后顺序不能证明因果关系。

[两款模型的报告和统计](../experiments/xinference_vllm/evidence/) · [单卡复现](../experiments/xinference_vllm/REPRODUCE.md) · [接入自己的测试服务](../experiments/xinference_vllm/README.md)

## 改变批量后，答案会变吗？

在内置实验中，我们让 Qwen3-8B 做四选一题 **39 + 40**。每次都用相同的未压缩前缀缓存，依次输入三个固定词元，再给四个选项打分。只改变同一道题放在一起算的份数。

| 一批算几份 | 与 16 行相比，最早在哪里看到差异 | 选出的答案 |
| --- | --- | --- |
| 16 行 | 参考组 | **79** |
| 15 行 | 第 3 步，第 3 层 | **89**，两个选项并列第一 |
| 2 行 | 第 2 步，第 2 层 | **79** |

**输出一致，也可能一起答错。** [在 RTX 4090 上直接加载 Qwen3-8B](../experiments/qwen3_8b/live/) 后，我们用同一条提示让模型从整个词表选词。16、15、2、1 行的前 8 个词元完全相同，开头都选了 C（89）。人工核对题目，正确选项是 D（79）。两次实验的显卡和解码方式都不同，不能单凭结果判断哪个因素导致了变化。

**为了提高吞吐量，服务会把多个请求放在一起算。** 批量变化可能改变矩阵形状。GPU 可能换一种顺序做加法，让[浮点舍入结果](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html#batched-computations-or-slice-computations)略有不同。两个候选分数很接近时，这点差异就可能改变排名。KV Retrace 分别标出最早观察到差异的位置和首次改选的步骤。这道题不能确定具体哪个内核造成了差异，也不能用来估算出错率。

**节省显存和显存紧张要分开看。** 主动[压低 KV 缓存的存储精度](https://huggingface.co/docs/transformers/en/kv_cache#quantized-cache)会舍入数值。另一种情况是 KV 空间不足时，[vLLM 可能暂停请求，稍后重算](https://docs.vllm.ai/en/latest/configuration/optimization/#preemption)。如果恢复时分到不同大小的批次，也可能出现上面的差异。本例直接改变批量，没有压缩缓存，也没有触发显存不足。

## 不用显卡，先看三份实测报告

用 Python 3.11 及以上版本运行下面的命令，无需下载模型。

```sh
git clone https://github.com/nickfast2025/kvretrace.git
cd kvretrace
python -m pip install .
kvretrace view experiments/xinference_vllm/evidence/qwen3-8b/probe-1.json --html water.html
kvretrace batch --html batch.html
kvretrace causal --html causal.html --json causal.json
```

打开 **`water.html`**，点右上角的中文，在 `water` 下查看两条请求逐步变色的过程。换用 `qwen3-0.6b/probe-1.json` 并指定新文件名即可查看小模型报告。也可以把自己的 `inspect` 导出的 JSON 交给 `view`。只有文本的服务只能定位字符差异，定位到层需要另外部署探针。

打开 **`batch.html`**，点右上角的中文。在第一题切换 15 行和 2 行，就能看到数值变化和改答案的区别。

## 一个缓存值能改变后面的输出吗？

打开 **`causal.html`**，从 32 道实测题中的水壶题开始。先让同一问题单独算一次，再复制成四行一起算。两次计算本身就产生了不同的缓存值。为了验证其中一个数值是否足以影响选词，我们才固定批量，把另一次实测的值换进来。三个按钮对应下面三组对照。

![单值替换报告中，原始批量在第 31 步分歧，反向替换后到第 52 步才偏离四行基线](causal-zh.png)

| 选项 | 改动 | 实测结果 |
| --- | --- | --- |
| 只改批量 | 同一提示单行运行和复制成四行运行 | 第 31 步单行选 `###`，四行首行选 `##` |
| 正向替换 | 固定单行，换入四行的历史值 | 换入全部历史仍选 `###`。只换一个 V 值却改选 `##`，两次都匹配四行的 112 个词元 |
| 反向替换 | 固定四行，把第一行的同一位置换成单行的值 | 干预当步原始分数指纹一致。连续 21 步选词相同，第 52 步才从 ` and` 变为 ` (` |

这是一个经过搜索和对照复验的例子。替换的值留在缓存中，后续步骤仍可读取。实验未评价答案对错。若只需定位批量变化后最早出现差异的层，可先用下方的 `batch`。只访问服务接口时用 `inspect`。

**用公开版直接跑 8B，复现了什么？** [两轮实测、四个独立进程](../experiments/qwen3_8b/live/#water-jug-prompt) 都在第 31 步首次改选，找到了第 4 层同一个 K 分量。固定单行后只换这一个数，选词从 `###` 变成 `##`，程序确认生成的 112 个词元都与四行首行相同。反向替换这个 K 分量，直到第 112 步也没有改选。上表第 52 步的延迟分歧来自另一次实验，改的是第 1 层的 V 分量。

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

### vLLM 返回的文字一样，能看出分数变化吗？

在支持返回原生词元 ID 和对数概率的测试服务上运行下面的命令。请换成实际地址和模型名称。聊天接口把 `--api completions` 改为 `--api chat`。

```sh
kvretrace inspect --endpoint http://127.0.0.1:8000/v1 --model my-model \
  --api completions --prompts examples/inspect.ndjson --concurrency 1,2,4 \
  --max-tokens 112 --token-ids --logprobs --html scores.html --json scores.json
```

先看两次单请求的分数是否稳定，再展开同一条并发回复。假如第 53 个词元才改选，工具只比较前 52 步中选中同一词元时的对数概率。组内最早的分数变化和改选可能来自不同回复。

“一致”表示实际比较过的分数完全相同。“无共同词元”表示第一步就改选。“未测得”表示缺少可对齐的词元或分数。再小的分差也会计入，详情列出比对步数和最大绝对差。仅凭分差无法判断答错、定位 KV 层或确定原因。[字段说明](inspect.md#compare-scores-on-a-direct-vllm-service)

### 可以在自己的 Xinference 上读到原生词元和层号吗？

**vLLM 后端**可用[单副本接入示例](../experiments/xinference_vllm/README.md)。
`--xi-vllm-log` 先按请求核对引擎、副本和词元数，另加 `--xi-vllm-trace-dir` 后再逐步核对模型实际输入、采样结果和最新位置的各层 KV 指纹。
同一台机器上测试 Qwen3-0.6B，自行车题两路并发时，第 2 步第 2 层首次看到指纹差异，第 19 个词元出现不同。四路并发也有指纹差异，前 64 个词元保持一致。它们说明数值和输出需要分别检查。

**Transformers 后端**

有权限启动本机测试服务时，可按[本地探针说明](../experiments/xinference_native/README.md)启用 `--xi-trace-dir`。在已验证的 Qwen3 配置中，探针读取每次前向的实际行数、选中词元 ID，以及每层最新位置的 K、V 指纹。4 行的一个实测例子中，第 2 步第 2 层已有指纹差异，直到第 99 个词元才从 ` exped` 变为 ` long`。这只定位到首次观测点。

## 只改批量，模型从哪一步、哪一层开始不同？

前面生成的 `batch.html` 包含 14 道 Qwen3-8B 实测题。要单独导出数据，运行 `kvretrace batch --json batch.json`。以第一题 **39 + 40** 为例，点击批量按钮切换。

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
