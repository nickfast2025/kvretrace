# P2 · 在固定批量下替换历史 KV

本实验检验一个具体问题。在输入和批量不变时，把单行历史缓存中的一个数换成四行运行时实测的值，能否改变下一次选择？这是一项离线干预实验。它直接调用 Xinference 的 PytorchChatModel.batch_inference，无需启动 HTTP 服务。不要把写入探针装入服务进程。

## 先查已有结果

解压实验包后打开 index.html。以下命令只需要 Python 3.11 或 3.12 标准库。从解压目录执行。

~~~bash
python -B p2/audit.py data
~~~

审计会核对两轮交叉实验、原始无探针对照指纹、筛选范围、固定位置复验、写入范围记录以及候选和输出的一致性。它只能检查记录之间的关系。验证实际缓存写入需要重新运行模型。data/fixed.jsonl 只保留 P0 第一组中 solo 和 four 的 stock 记录。包内包含公开问题的候选词元 ID，无模型权重或完整回复。

## 案例及其边界

固定公开问题 “Describe five surprising uses for a bicycle.”。一次送入 1 份或 4 份完全相同的请求，比较第 0 行，检查其余行未变。温度为 0，关闭思考模式。比较实际返回的前 112 个词元 ID。生成步、层从 1 起算，行、头、位置、特征从 0 起算。

- 原始两次运行的前 98 个输出 ID 一致，第 99 个不同。早在预测第 2 个词元时，第二层新写入的 K 和 V 分别已有 204 和 391 个数值不同。只换这里的 K、V 或两者，在本例中会提前到第 22 步出现变化。首次测到差异的位置不能直接解释原有分歧。
- 预测第 99 个词元前，已缓存 20 个输入位置和 97 个生成位置，当前输入是第 98 个词元。单行换入四行完整历史会复现四行输出，反向交换没有复现单行输出。单换输入提示部分未改变结果。
- 逐组筛选后，找到第二层 V 的位置 23、头 0、特征 21。它对应第 4 个生成词元，预测第 5 个词元时写入。把 0.279296875 换成 0.28125，单行在第 99 个词元从 ID 30627 变成 1293。固定坐标复验两次，均与四行输出一致到 112。把同一替换提前到第 6 步前，单行第 22 步、四行第 55 步才首次偏离各自基线。干预后允许模型自然继续生成。
- 固定坐标的验证按 BF16 的完整 16 位字检查净改动数。替换一个数值并不意味着只翻转一位。复验沿用选点时的问题，结论限于该模型、提示、时刻和运行环境。未证明唯一原因、必要性、答题对错、发生率或修复收益。实验没有加入 INT4 或 INT8 压缩。

## 可选的本地 GPU 复现

使用已有权重、独立的 Linux 或 WSL 环境。实测版本为 Python 3.12、Xinference 5.1.0、Transformers 4.57.3、PyTorch 2.9.1 CUDA 12.8，单张 RTX 4070 Laptop GPU，BF16。不同设备、内核、分词器、权重或依赖可能不满足该案例的前提，脚本会在基线不符时停止。先从解压目录执行以下命令，把 MODEL 改为实际目录。源码目录中也可使用同样的目录布局。

~~~bash
set -eu
umask 077
MODEL=/path/to/Qwen3-0.6B
unset KVR_XI_TRACE_DIR KVR_XI_P0 PYTHONPATH
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0
export XINFERENCE_ENABLE_VIRTUAL_ENV=0 XINFERENCE_DISABLE_METRICS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
out=$(mktemp -d)
echo "$out"
cp data/fixed.jsonl "$out/"
python -Bu p2/causal.py --model-path "$MODEL" --p0 "$out/fixed.jsonl" --output "$out/round1.jsonl"
python -Bu p2/causal.py --model-path "$MODEL" --p0 "$out/fixed.jsonl" --output "$out/round2.jsonl" --reverse
python -Bu p2/scan.py --model-path "$MODEL" --p0 "$out/fixed.jsonl" --output "$out/scan.jsonl"
python -Bu p2/spot.py --model-path "$MODEL" --p0 "$out/fixed.jsonl" --output "$out/spot.jsonl"
python -B p2/audit.py "$out"
~~~

只复验固定坐标可单独运行 spot.py。仅有源码时，可使用先前的 P0 fixed.jsonl 作为对照，或省去复制命令和全部 --p0 参数，后者不会验证无探针对照。输出文件用独占新建模式写入。

## 记录约定

1. causal.py 在两个批量下分别运行对照和交叉替换。第二次颠倒干预组顺序。归档的首轮只记录原始候选分数和实际 ID，第二轮增加了施加采样处理后的 choice 与 original。当前脚本两轮都会记录这些字段。
2. scan.py 保存第 99 步前向输入，每种批量试 87 种列组合，从能改选的单列里最多取 6 个继续缩小范围。分组搜索不保证找到最小集合。命中后重新从提示开始推理，核对词元、候选分数指纹和历史。
3. spot.py 在新进程固定同一坐标，不再搜索。包含同值回写、替换再撤回、正反向和提前替换。检查每次写入前后的整行 K/V 位模式。没有强制选择词元。
4. first_change 是相对本批量原输出的首次不同步，null 表示在 112 步内未见。choice 和 original 是截至第 99 步第一次分歧处的处理后前两名，必要时用原采样处理器重新计算并与实选 ID 核对。候选顺序随排名变化，比较时按 ID 对齐。只有 shared_prefix98 为真才可在相同上下文解释第 99 步的原始分数。KV 指纹的范围与 P0 一致，覆盖预测第 1 至 112 个词元的位置。
