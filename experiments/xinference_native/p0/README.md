# P0 · 采集会改变被测结果吗？

用同一套 Qwen3-0.6B 权重做两项独立检查。在线对照覆盖真实服务调度及记录开销，固定批量对照在同一模型上直接调用 Xinference 的批推理函数，排除请求到达顺序。实验只用于诊断工具的验证。

## 前提

沿用[本地探针实验](../README.md)的隔离环境、模型配置、登录流程与权限约束。所有命令从 experiments/xinference_native 目录执行。仅适用于 Xinference 5.1.0、Transformers 常规批处理、max_num_seqs=16、单副本、Qwen3-0.6B、BF16、关闭思考、非流式、无其他流量。测试机必须能容纳该配置。服务及测试客户端用同一系统用户，只监听本机。

在服务终端建立私有目录并记下路径。第二个终端使用同一路径。勿公开其中的 traces、fixed_traces 或登录凭据。服务端记录包含可反推原文的词元 ID。测量结果中的摘要也可用于匹配已知文本。

~~~bash
umask 077
export ROOT="$(mktemp -d)"
mkdir "$ROOT/traces" "$ROOT/fixed_traces"
echo "$ROOT"
~~~

## 在线对照

按表中的次序启动三次独立服务。每次等模型就绪，再在客户端执行对应测量。每次测量结束后卸载模型并停止该测试服务，避免后台流量。服务进程使用同一端口或按需更换，客户端连接参数应同步调整。

| 次序 | 服务启动命令 | 客户端测量命令 |
| --- | --- | --- |
| 1 | `env -u PYTHONPATH -u KVR_XI_TRACE_DIR -u KVR_XI_P0 xinference-local --host 127.0.0.1 --port 9997` | `measure stock-pre --stock --blocks 2` |
| 2 | `KVR_XI_P0=1 KVR_XI_TRACE_DIR="$ROOT/traces" PYTHONPATH="$PWD/hook" xinference-local --host 127.0.0.1 --port 9997` | `measure main --blocks 8` |
| 3 | `与第 1 次相同` | `measure stock-post --stock --blocks 2` |

第二个终端定义以下函数。每次测量前重新获取对应服务的有效凭据。程序不自动重试或覆盖已有文件，失败后请在新目录重新采集，避免拼接不完整的轮次。

~~~bash
umask 077
export ROOT=/path/from/server/terminal
export KVR_XI_TRACE_DIR="$ROOT/traces"
export XI_UID=kvretrace-qwen3
measure() {
    local name="$1" key
    shift
    read -rs -p 'Xinference test bearer credential ' key
    XI_KEY="$key" python -Bu p0/run.py --base http://127.0.0.1:9997 \
        --model "$XI_UID" --output "$ROOT/$name.jsonl" "$@"
}
~~~

- 四个工作负载为同一英文自行车题并发 1、4、16，输出上限分别为 112、112、64，以及短算术题并发 4、上限 32。每波的提示词完全相同，temperature=0。一次并发请求组称为一波。每个服务先预热 6 波，不计入统计。每波内请求从屏障同时释放并检查时间重叠。上一波完全结束且核验通过后再等 150 ms。
- 主实验为每个负载做 8 个区组，每个区组 4 波，按平衡顺序轮换。A、B 均绕过采集，但保留分派逻辑。L 记录词元与物理行数、行号，仍会解码和写盘。F 在此基础上复制末位置的逐层 K/V 并记录指纹。F 相对 L 的耗时差还包含序列化等开销。原版服务前后各 2 波每负载，单独列出用于观察重启和时间漂移。
- 耗时从最早一次 HTTP 请求开始到整波最后的响应体收完，含建连和服务内记录。先逐区组用 A、B 均值作参照计算相对差，再取中位数。自然波动参照为 A、B 差的绝对值除以二者均值。小样本无法断言性能等效或估计线上尾延迟。
- 相同输入的响应按可见文本摘要、完成原因、输出词元计数组成多重集。请求先后顺序忽略，重复次数保留。另在 L/F 比较每条请求逐步的物理行数和行号。仅当整波形状轨迹多重集一致时，比较相同行迹的输出 ID 摘要。记录不包含同批其他请求的身份或内核运行细节。A、B 和原版没有内部轨迹，不能反推其调度。文本变化也不代表答错。

## 固定批量与汇总

停止第三次服务后，设置 MODEL 为本机完整 Qwen3-0.6B 权重目录。以下命令不会启动服务。

~~~bash
MODEL=/path/to/Qwen3-0.6B
KVR_XI_P0=1 KVR_XI_TRACE_DIR="$ROOT/fixed_traces" PYTHONPATH="$PWD/hook" \
  python -Bu p0/fixed.py --model-path "$MODEL" --rounds 2 --output "$ROOT/fixed.jsonl"
python -B p0/analyze.py "$ROOT" > "$ROOT/summary.json"
~~~

固定组只跑自行车题，宽度 1、4、16，正序和倒序各一轮。stock 采用未包裹的原始内部函数，在同一模型内直接推理。各宽度的第一次 stock 作为参照，剔除自比后每种宽度有 7 次比较。结束后统一取预测位置的 28 层 K/V 字节指纹、可见词元 ID、文本和长度。首个位置是提示末尾，末个位置预测最后一个可见词元，排除额外的对齐步。F 还逐步核验采集记录与终态对应位置。固定组不测 HTTP、动态调度和整个历史缓存。

汇总需要四个 JSONL 文件。结果中 cases 下的 changed_waves 记录成对比较中响应多重集不同的波数，nonuniform 为至少有一步行数偏离客户端并发数的波数。shape_matches 为 L/F 整波轨迹对应的波数，为零时没有可比 ID。fixed 下的 mismatches 按行统计。aligned_http_waves 仅计实际观测到全程固定行数且物理行号一一对应的在线波次。
