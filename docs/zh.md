# KV Retrace 追踪缓存恢复后的误差传播

[English](../README.md) · [实验说明](method.md) · [输入格式与持续集成](traces.md)

**旧 KV 已经恢复，模型为什么过了几十步才改口？**

我们用 Qwen3-0.6B 做了一次短时干预。前 12 个 token 正常生成，只在第 13、14 步读取经过 INT4 模拟量化的旧缓存。随后换回全部原始旧缓存，逐层确认旧位置的 K 和 V 数值相同。此时两步新写入的 KV 仍有偏差。

恢复后的前 47 个 token 完全相同。第 48 个才出现差异，一路选择了 `benefits`，另一路选择了 `importance`。把这两步新写入的 KV 也换成基线值，输出就与基线一致直到本次记录结束。

![缓存恢复后的候选分数变化](recovery.png)

图中展示两个分支在相同输入下，对整个词表给出的分数差绝对值的最大值。恢复后第一次测到 0.578，第 25 步升到 1.281，约为前者的 2.22 倍。首次选词变化发生得更晚，当时分数偏差反而小了。这个倍率只描述所选轨迹中的一次回升，不能推成固定放大倍数或准确率下降。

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

第一条使用合成样例，可替换为自己的逐词记录。第二条汇总另一组 DeepSeek 实验。恢复时仍在生成且前文相同的 208 组记录里，49 组随后改词。只看恢复后 8 步会漏掉其中 34 组。按严格末行规则，一组由对变错，一组由错变对。不同模型复用了相同题目。

v0.1 主要诊断暂时降精度后的误差残留。实时探测支持本地全注意力 Qwen3 和 Llama 架构的 safetensors 检查点。DeepSeek 三模型数据来自先前的独立实验，暂不提供线上推理服务或实际多卡迁移的评测。
