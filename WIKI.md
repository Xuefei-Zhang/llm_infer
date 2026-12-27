# 用 NumPy 读懂一次语言模型推理

在这个项目里，输入 `Hello, world!`，可以从 4 个整数一直追到第 5 个词元的抽样概率。它适合熟悉 C++ 数组和矩阵乘法、想逐步检查 Transformer 推理过程的读者。

**模型只有 20 个词元，权重随机初始化，未经训练。** 对话、翻译、问答和摘要示例用来观察提示如何进入同一套生成循环。判断程序是否正确，应检查词元编号、张量形状、注意力权重和采样分布。生成句子是否通顺无法衡量这里的实现。

## 1. 从项目根目录运行

只需 Python 3 和 `requirements.txt` 中的 `numpy>=1.21.0`。建议在已有的项目虚拟环境执行。示例无需模型文件、网络推理接口或 GPU。

```bash
python3 -m pip install -r requirements.txt
python3 llm_inference.py
python3 use_cases.py
python3 -m unittest discover -s tests -v
```

两个脚本都会先把 NumPy 随机种子设为 42。主程序运行两组续写，`use_cases.py` 依次运行文本续写、聊天、指令、创作、问答和摘要，共 17 条提示。相同环境中重新运行，生成序列可复现，耗时会变。作为模块导入时，调用方可自行在构造模型前设定种子。

### 做一次可以核对的实验

```python
import numpy as np
from llm_inference import SimpleLLM, Tokenizer, generate_text, sample_next_token

np.random.seed(42)
t = Tokenizer()
m = SimpleLLM(len(t.vocab), embed_dim=9, num_heads=3, num_layers=1, max_seq_len=8)
ids = np.array([t.encode("Hello, world!")])
print(ids.tolist(), m.forward(ids).shape)
print(sample_next_token(np.log([0.25, 0.15, 0.60]), top_p=0.5))
print(generate_text(m, t, "Hello, world!", max_new_tokens=10, top_k=1))
```

前两行应输出 `[[4, 16, 5, 18]] (1, 4, 20)` 和 `2`。第 2 号候选已占 60% 的概率，足以独自达到 50% 的阈值。最后一次调用会打印进度，提示占用 4 个位置，上下文只剩 4 个位置，所以最多再生成 4 个词元。在 Python 3.12.3、NumPy 2.2.6 的验证环境中，返回值为 `hello, world!?? you?`。

## 2. 从哪里读源码

| 文件 | 建议关注的内容 |
|---|---|
| `llm_inference.py` | `Tokenizer`、`SimpleLLM.forward`、`TransformerBlock`、`AttentionLayer`、`FeedForwardNetwork`、采样和生成循环 |
| `use_cases.py` | 六种提示拼接方式。`_run_example` 在同一组提示中复用一套模型参数 |
| `tests/test_inference.py` | 分词、精确概率、注意力数值、张量边界和停止条件 |
| `tests/__init__.py` | 让标准库测试发现机制从根目录找到测试包 |
| `requirements.txt` | 运行和测试共用的 NumPy 依赖 |
| [README.md](README.md) | 英文快速开始和最小示例 |
| [llm_inference_explained.md](llm_inference_explained.md) | 英文 Mermaid 流程图、C++ 内存布局类比和计算量分析 |

第一次阅读时可从 `generate_text` 进入 `SimpleLLM.forward`，看清一次前向计算的输入和输出，再进入单个 Transformer 块。回到循环后，重点看为什么只取 `logits[0, -1]`。

## 3. 跟踪四个词元的形状

设批量大小为 B，序列长度为 T，模型宽度为 D，注意力头数为 H，每头宽度为 d = D / H，词表大小为 V。上面的例子使用 B=1、T=4、D=9、H=3、d=3、V=20。

| 步骤 | 例子中的形状 | 数值的含义 |
|---|---|---|
| 分词 | `[1, 4]` | `hello`、逗号、`world`、感叹号 |
| 查表并加位置编码 | `[1, 4, 9]` | 4 个位置各有一个 9 维向量 |
| 分别投影并拆分 Q、K、V | 每个 `[1, 3, 4, 3]` | 3 个头分别处理 4 个位置 |
| 注意力分数和权重 | 各 `[1, 3, 4, 4]` | 每个查询位置对所有键位置的分布 |
| 合并各头并投影 | `[1, 4, 9]` | 宽度恢复为 9，可以和输入逐元素相加 |
| 前馈网络 | `[1, 4, 36] → [1, 4, 9]` | 每个位置独立执行线性变换、ReLU 和第二次线性变换 |
| 词表投影 | `[1, 4, 20]` | 每个位置给出 20 个未归一化分数 |
| 选最后一个位置 | `[20]` | 下一词元的候选分数 |

`Tokenizer.encode` 先转小写，保留 `<pad>`、`<unk>`、`<s>`、`</s>` 四个特殊标记，再按词和标点切分。一个陌生单词只产生一个 `<unk>`。空白在编码时被跳过，解码会补回常规词间空格，无法还原原文大小写、空白或未知词拼写。词表还保留了显式空格 ID 19，可能被模型抽到。

把词嵌入表看作 C++ 行主序缓冲区，第 `id` 行第 `j` 维的下标为 `id * D + j`。负 ID 必须在索引前拒绝，否则 NumPy 会从表尾反向取值。位置编码在偶数维使用正弦、奇数维使用余弦。D 为奇数时，最后一个正弦分量单独保留。

每个 Transformer 块依次执行注意力、残差相加、层归一化、前馈网络、残差相加和第二次层归一化。两次归一化都沿最后一维计算，方差加 `1e-6` 后开方。模型可堆叠多个块，最后投影为 logits。采样在 `forward` 返回之后执行。

## 4. 为什么后文不会影响前文

每个头先计算 `Q Kᵀ / √d`，加上遮罩后对最后一维做 softmax，再乘以值矩阵。三词元序列使用下面的加法遮罩。

```text
           键 0    键 1    键 2
查询 0       0    -inf    -inf
查询 1       0       0    -inf
查询 2       0       0       0
```

假设所有可见位置的分数相同，三个值分别为 1、3、8。第一行只看见 1，第二行取前两个值的均值 2，第三行得到均值 4。把最后一个值改成 80，前两行仍应是 1 和 2。测试用这个性质检查遮罩方向，也逐项比较整批输出与单独前缀的 logits。

`AttentionLayer` 接受能广播到 `[B,H,T,T]` 的数值加法遮罩。布尔值相加只会改变分数，无法表达负无穷，因而被拒绝。整行遮住或出现 NaN、正无穷时会报错。`SimpleLLM.forward` 自动创建因果遮罩，未按 `<pad>` 自动屏蔽填充位置。

## 5. 采样顺序和停止规则

1. `temperature` 必须是有限正数。较小的温度使高分候选更集中。用 `top_k=1` 可以选择最高分词元。
2. `top_k` 为非负整数。0 或大于等于词表大小时保留全部候选。其余情况保留前 k 个并重新归一化，同分时 ID 小的排在前面。
3. `top_p` 的范围为 [0, 1]，两端关闭筛选。中间值会取累计概率首次达到阈值的最短前缀，包含跨过阈值的候选。重新归一化后按原始词元 ID 抽样。

例如三个词的概率为 `[0.50, 0.30, 0.20]`。先做 `top_k=2` 后得到 `[0.625, 0.375, 0]`。此时 `top_p=0.60` 只会抽到第一个，`top_p=0.70` 会保留前两个。测试直接检查交给随机抽样函数的概率向量。

| 输入或边界 | 程序行为 |
|---|---|
| `input_ids` 为空、非二维、非整数，或 ID 不在 `[0,V)` | `forward` 抛出 `ValueError` |
| 宽度不能被头数整除，或配置维度非正 | 构造模型时抛出 `ValueError` |
| 提示为空或全为空白 | 用内部 `<s>` 启动，占一个位置，返回时隐藏这个起始标记 |
| 提示长度超过 `max_seq_len` | 直接报错，保留调用者决定如何缩短提示的权利 |
| 提示刚好填满上下文，或 `max_new_tokens=0` | 只返回解码后的提示，跳过前向计算 |
| 抽到 `</s>` | 保留该标记并立即停止 |
| 生成长度达到请求值或上下文上限 | 结束循环并返回解码后的提示与续写 |

## 6. 如何验证和判断限制

```bash
OPENBLAS_NUM_THREADS=1 python3 -B -W error -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python3 -B -O -W error -m unittest discover
```

第一条命令将运行时警告视作错误，方便发现无效除法和数值问题。第二条在优化模式下重跑，验证参数检查仍然生效。19 个测试覆盖分词、采样、前向计算和生成四组行为。测试用小矩阵、固定权重或受控的抽样结果，避免靠随机文本判断成败。

当前实现使用 CPU 上的 NumPy。每层每个头都构造 T×T 的注意力矩阵，注意力权重占用随 `B × H × T²` 增长。生成每个新词元时会重新计算完整前缀。这里没有 KV 缓存、量化、训练、外部权重加载或批量生成接口。`forward` 可以同时处理多条等长输入，`generate_text` 每次处理一条提示。
