# README

# 中文 Word2Vec 实践：从 Gensim 到 PyTorch 实现

本项目通过两个 Jupyter Notebook 展示了中文 Word2Vec 模型的训练与应用。  
- **case1.ipynb**：基于 `gensim` 库，在《三国演义》文本上快速构建词向量，并进行相似度计算与类比推理。  
- **case2.ipynb**：从零实现 Skip-gram with Negative Sampling (SGNS) 的 PyTorch 版本，在新闻数据集上训练词向量，并提供内在评估（语义相似度、类比推理）和外在评估（分类任务、聚类分析）的完整流程。

## 项目结构

```
.
├── case1.ipynb               # Gensim 实现，使用三国演义文本
├── case2.ipynb               # PyTorch 实现，使用新闻文本（需准备 train.txt）
├── sanguoyanyi.txt           # 三国演义文本（需自行准备或替换）
├── train.txt                 # 新闻数据集（示例格式：每行 标签\t文本内容）
└── README.md                 # 本文件
```

## 环境依赖

建议使用 Python 3.8+，并安装以下依赖：

```bash
pip install jieba gensim torch numpy scikit-learn scipy
```

- **jieba**：中文分词
- **gensim**：用于 case1 的 Word2Vec 训练
- **torch**：用于 case2 的 PyTorch 模型实现
- **numpy, scipy, scikit-learn**：数据处理与评估

## 数据准备

### case1：三国演义
将《三国演义》全文保存为 `sanguoyanyi.txt`（UTF-8 编码），置于 notebook 同级目录。  
代码中 `read_chinese_file_to_sentences` 函数会自动进行清洗和分词。

### case2：新闻语料
需要准备一个名为 `train.txt` 的文本文件，每行格式为：

```
标签\t文本内容
```

例如：
```
体育\t中国男篮大胜对手
财经\t股市今日震荡收红
```

文件中的标签会用于外在评估中的分类任务。如果无标签，可修改代码仅进行词向量训练。

## 案例说明

### 1. case1.ipynb – Gensim 版 Word2Vec

**主要步骤**：
- 读取文本文件，利用正则清洗（去除特殊符号、空白）
- 使用 jieba 分词，将文档转换为句子列表（每个句子为词列表）
- 训练 Gensim Word2Vec 模型，参数：
  - `vector_size=100`
  - `window=5`
  - `min_count=8`
- 保存模型，并演示：
  - 相似词查询（如与“刘备”最相似的词）
  - 类比推理（如“刘备 - 张飞 + 关羽”）
  - 两词相似度计算（如“刘备”与“曹操”）

**示例输出**（基于三国演义）：
```
语义相似性（与“刘备”最接近的词）：
便: 0.53
孙坚: 0.51
矣: 0.50
...

类比推理（刘备 - 张飞 + 关羽）结果：
董卓: 0.5556
等: 0.5503
...

'刘备' 与 '曹操' 的语义相似度为: 0.4837
```

### 2. case2.ipynb – PyTorch 版 Word2Vec（含评估）

**主要步骤**：
- 数据加载与预处理：读取 `train.txt`，提取文本内容
- 分词：使用 jieba，过滤长度为 1 的词
- 构建词汇表：根据 `min_count` 过滤低频词
- 生成训练样本：Skip-gram 模式，产生 (目标词, 上下文词) 对
- 负采样：根据词频的 3/4 次方分布随机采样负样本
- 定义 PyTorch 模型：`Word2VecModel` 包含 target 和 context 嵌入层
- 训练循环：支持 GPU 加速，记录损失与耗时
- 参数调优：可修改 `experiment_params` 中的超参数（词向量维度、窗口大小、负样本数等）
- 词向量提取与保存：将最终嵌入保存为 `word_vectors.pt`
- 相似度与类比推理测试（自实现）
- **评估模块**（`Word2VecEvaluator`）：
  - 内在评估：语义相似度（Spearman 相关系数）、类比推理（Top-3 命中率）
  - 外在评估：分类任务 F1 提升度（与随机基线对比）、聚类轮廓系数

**示例输出**（基于新闻数据）：
```
========================================
内在评估
语义相似度准确率：71.43%
类比推理Top3命中率：75.00%

外在评估
下游任务F1-score对比：+58.98%提升
聚类分析轮廓系数：0.1155
========================================
```

## 使用方法

### 运行 case1
1. 将 `sanguoyanyi.txt` 置于 notebook 同级目录。
2. 运行所有单元格，模型会自动训练并输出结果。

### 运行 case2
1. 准备 `train.txt` 文件，格式如上述。
2. 运行所有单元格，训练和评估会自动执行。  
   - 训练超参数可在 `experiment_params` 字典中调整。
   - 评估部分会使用数据中的标签（若数据无标签，需注释相关代码）。

## 注意事项
- case2 中若使用 GPU，需要安装 CUDA 版本的 PyTorch。
- 训练数据较大时，建议适当调大 `batch_size` 和 `num_workers` 以加速。
- 评估中的分类任务使用了逻辑回归，需要确保标签类别数不少于 2。

## 扩展建议
- 可尝试不同超参数组合，观察对最终词向量的影响。
- 将训练好的词向量用于下游 NLP 任务（如文本分类、命名实体识别）。
- 使用 t-SNE 或 PCA 对词向量进行可视化。

## 引用
- Gensim: https://radimrehurek.com/gensim/
- PyTorch: https://pytorch.org/
- Mikolov et al., “Efficient Estimation of Word Representations in Vector Space”, 2013

---

**Happy Embedding!**