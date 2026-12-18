# 胡言乱语模型 · Gibberish Model

一个只会一本正经胡说八道的字符级 GPT，从零训练，语料是程序生成的 20 万句伪中文（词块打乱、语法摧毁）。它不知道任何真事，输出全是幻觉——这正是它的全部功能。

> 据记载，月亮在1890年一了叠折本没有，书的字所等表钟以于444。
> 科学，出指家月71在年16亮测量了第七个星期八，所以教授等于166。

## 规格
- 架构：字符级 GPT，6 层 / 6 头 / 384 维，上下文 256，词表 134
- 训练：Kaggle 双 Tesla T4，30,000 步，约 41 分钟，最终 loss ≈ 0.631
- 权重：[Hugging Face 下载 gibberish.pt](https://huggingface.co/atachi-iroha/gibberish-model)（42 MB，含词表与配置）

## 使用
```bash
pip install torch
python generate.py "据记载，"
```

## 文件
- `gibberish.pt` — 模型权重
- `generate.py` — 生成脚本
- `train_gibberish.py` — 完整训练脚本（语料生成 + 训练）
- `train-report.json` — 训练报告与样例

MIT License. 拿去玩，别拿它当真。
