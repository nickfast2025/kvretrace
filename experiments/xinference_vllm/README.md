# Xinference 使用 vLLM 时，怎样定位并发分歧？

这个实验在本地测试服务上把同一次请求的四份记录关联起来。服务日志给出引擎和副本序号。引擎终帧给出真实输入和输出词元。工作进程记录每步实际合批和最新位置的逐层 KV 指纹。最后用 HTTP 返回的正文、结束原因和计数核对。它只观测这次运行，不改选词、路由或缓存。

## 先看两款模型的实测

在仓库根目录安装 `python -m pip install .` 后，可直接打开离线报告。

```sh
kvretrace view experiments/xinference_vllm/evidence/qwen3-8b/probe-1.json --html water.html
kvretrace view experiments/xinference_vllm/evidence/qwen3-0.6b/probe-1.json --html bicycle.html
```

查看 [6 道题、两轮对照的完整记录](evidence/README.md)，或按[单卡复现说明](REPRODUCE.md)运行 `panel.py`。探针依赖特定版本的内部接口，并会影响时序。8B 的四路并发请求延迟中位数在两次部署中分别为 1,353.58 和 1,554.12 毫秒，后者高约 14.8%。关闭探针的对照组总是先跑，无法从中单独估算探针开销。

## 早期两题试跑（独立于上面的六题实验）

使用 Xinference 5.1.0、vLLM 0.16.0、PyTorch 2.9.1+cu128、Transformers 4.57.3 和 Qwen3-0.6B。WSL 上单张 RTX 4070 Laptop GPU，单副本、BF16、FlashAttention、eager、同步调度、无前缀缓存，关闭思考，最多生成 64 个词元。使用 [两道公开测试题](../../examples/inspect.ndjson)。每题先发两次串行，再发两路和四路并发。关闭探针跑两轮，重新部署开启探针再跑两轮。每次部署另有一次相同的预热，未计入结果。

| 题目 | 并发 | 每轮首次观测到的最新位置 KV 差异 | 每轮输出相对串行基线 |
| --- | ---: | --- | --- |
| 39 + 40 | 2 和 4 | 第 2 步，第 1 层 V | 6 条均相同，正常结束 |
| 自行车用途 | 2 | 第 2 步，第 2 层 K 和 V | 2 条均从第 19 个词元开始不同，对应第 76 个字符 |
| 自行车用途 | 4 | 3 条在第 1 步、1 条在第 2 步，均为第 2 层 K 和 V | 4 条在 64 个词元内相同，后续未知 |

两轮探针记录均符合上表。自行车题串行写到 `tool for remote work`，两路并发写到 `Tool for Construction`。第 2 步和第 19 步之间相隔 17 步。两者的先后顺序不能证明因果。加法题返回 `39 + 40 = 79.`，和目标字符串 `79` 不完全一致。报告的精确匹配检查也会计入格式差异。

64 条请求全部匹配到本次部署的 vLLM 副本 0。开启探针的 32 条请求共 1,216 个采样步，每步检查 28 层。每轮 12 条并发回复中，10 条在已返回窗口内词元一致但 KV 指纹有差异。两组按题目和并发度比较，串行回复一致，每组并发回复的可见文本、结束原因和输入输出计数按出现次数匹配。开启探针会同步读回 GPU 数据，可能改变调度和耗时。这里没有测量性能，没有跨副本验证，也不能推算总体出错率。

## 本地复现

仅适用于操作者管理的隔离 Linux 或 WSL 测试环境。下述命令假定已在同一环境安装以上依赖，有本地模型文件、可用 GPU 和独立的 Xinference 测试账户。源码从仓库根目录加载。请在私有目录保存日志，日志可能含管理信息，原始轨迹含可还原文本的 ID。单份诊断日志上限 32 MiB，请使用新文件且只取一个日志源。

**1. 启动服务。** 在仓库根目录执行以下脚本，先运行 `control`，等本轮采集完成并关闭服务后，换成 `probe` 重新执行。两轮使用同一个专用测试服务目录和模型，日志和轨迹分开保存。只绑定回环地址。

```bash
umask 077
MODE=control
export RUN="$(mktemp -d)"
echo "$RUN"
export XINFERENCE_HOME="$HOME/.kvretrace-xi-test"
export XINFERENCE_ENABLE_VIRTUAL_ENV=0 XINFERENCE_AGENT_DIAGNOSTICS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_HOST_IP=127.0.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_BATCH_INVARIANT=0 VLLM_NO_USAGE_STATS=1
export PYTHONPATH="$PWD/src"
unset KVR_XI_VLLM KVR_VLLM_TRACE_DIR
if [ "$MODE" = probe ]; then
    mkdir -m 700 "$RUN/worker"
    export KVR_XI_VLLM=1 KVR_VLLM_TRACE_DIR="$RUN/worker"
    export PYTHONPATH="$PWD/experiments/xinference_vllm/hook:$PWD/experiments/vllm_native:$PYTHONPATH"
fi
xinference-local --host 127.0.0.1 --port 9997 >"$RUN/server.log" 2>&1
```

**2. 部署一个测试模型。** 在第二个终端、相同 Python 环境和仓库目录内设置 `RUN` 为上一步打印的目录。为测试账户完成登录，令 `XI_KEY` 指向该服务有效的 Bearer 令牌内容。设置 `MODEL_DIR` 为本机 Qwen3-0.6B 模型绝对路径。以下操作通过本地 API 加载模型，会占用 GPU。请使用空闲的专用测试实例。

```bash
umask 077
export PYTHONPATH="$PWD/src"
export RUN XI_KEY MODEL_DIR
python - <<'PY'
import http.client, json, os
from pathlib import Path
run = Path(os.environ["RUN"])
model = Path(os.environ["MODEL_DIR"])
assert run.is_absolute() and (run/"server.log").is_file()
assert model.is_absolute() and (model/"config.json").is_file()
body = dict(model_uid="kvretrace-qwen3", model_name="qwen3", model_type="LLM",
            model_engine="vLLM", model_size_in_billions="0_6", model_format="pytorch",
            quantization="none", model_path=str(model), n_gpu=1, replica=1,
            enable_virtual_env=False, trust_remote_code=False, enable_thinking=False,
            dtype="bfloat16", enforce_eager=True, async_scheduling=False,
            attention_backend="FLASH_ATTN", enable_prefix_caching=False,
            max_model_len=512, max_num_seqs=8, max_num_batched_tokens=512,
            gpu_memory_utilization=0.48, generation_config="vllm")
if (run/"worker").is_dir():
    body["worker_cls"] = "kvr_worker.ProbeWorker"
conn = http.client.HTTPConnection("127.0.0.1", 9997, timeout=300)
conn.request("POST", "/v1/models?wait_ready=true", json.dumps(body),
             {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["XI_KEY"]})
response = conn.getresponse()
print("Model launch HTTP", response.status)
conn.close()
PY
```

**3. 确认部署成功后做对照。** 以下命令在两次部署中各运行一次，使用公开题，导出文件会包含题目和输出原文。请只在测试数据上启用 `--include-text`。删去它仍可生成单次报告，但无法逐字比较两次部署。可在正式对照前使用相同参数单独发一次加法题预热。完成后卸载本次测试模型并停止对应测试服务。

```bash
EXTRA=()
if [ -d "$RUN/worker" ]; then EXTRA=(--xi-vllm-trace-dir "$RUN/worker"); fi
python -m kvretrace inspect --endpoint http://127.0.0.1:9997/v1 \
  --model kvretrace-qwen3 --api-key-env XI_KEY --api chat \
  --prompts examples/inspect.ndjson --concurrency 1,2,4 --max-tokens 64 \
  --xi-vllm-log "$RUN/server.log" "${EXTRA[@]}" --include-text \
  --json "$RUN/report.json" --html "$RUN/report.html"
```

**4. 对比两次部署。** 令 `CONTROL` 和 `PROBE` 分别为两个实验目录。波内客户端返回顺序会变化，比较器对同一并发度下的完整输出按重复次数比对。它只接受单副本 0、两次串行稳定、并发请求完整重叠的记录。退出码 0 表示对照通过，1 表示观测不同或证据不足，2 表示输入无法读取或解析。

```bash
python experiments/xinference_vllm/compare_runs.py "$CONTROL/report.json" "$PROBE/report.json"
```

## 核验范围

- 只接受本机非流式、单条聊天输出。使用自动生成的请求标识和服务返回的聊天标识关联唯一的引擎事件。副本序号在重新部署后可复用。
- 引擎终帧必须完整。回执中的内部标识须和逐步轨迹完全相同，提示词元与采样词元逐项核对，正文按 UTF-8 摘要核对。结束词元计入采样步，即使在正文中不可见。
- 每步检查的是本次采样前最新输入位置的逐层 K、V 指纹。没有扫描整个历史前缀。指纹记录不能估算误差大小。并发数、同次前向的请求数、扁平化输入词元数分别统计。
- 缺少回执、步骤不全、证据冲突或无法稳定复测时，检查会失败或标为无法判定。普通远程 HTTP 接口无法提供此级别的内部定位。
- 两个探针只用于这种版本组合。服务通过原有的 `worker_cls` 加载工作进程，进程内的可选导入钩子记录 vLLM 终帧。未修改 Xinference 或 vLLM 安装文件。
