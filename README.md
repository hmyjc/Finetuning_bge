# BGE模型微调项目 - 数学错误概念预测

## 项目简介

本项目使用BGE（BAAI General Embedding）模型对多项选择题（MCQ）中的错误选项与数学误解概念之间的关联进行预测。通过微调BGE模型，实现错误选项与误解概念之间的精确匹配。

## 项目背景

本项目针对Kaggle竞赛 "eedi-mining-misconceptions-in-mathematics"，目标是识别学生在数学问题中选择错误答案背后的误解概念。

## 核心功能

### 1. 数据预处理与误解生成
- 使用 `Meta-Llama-3.1-8B-Instruct-AWQ-INT4` 模型生成错误选项背后的误解机制
- 将原始训练数据处理成适合模型训练的格式
- 提取题目的构造名称、问题文本、答案文本和误解信息

### 2. 正负样本构造
- 使用预训练的BGE模型对生成的误解和误解映射表（misconception_mapping.csv）进行向量相似度计算
- 检索相似度最高的前25个误解概念，构造训练样本
- 创建anchor-positive-negative三元组结构，过滤重复样本

### 3. BGE模型微调
- 使用 `BAAI/bge-large-en-v1.5` 作为基础模型
- 采用 `MultipleNegativesRankingLoss` 损失函数
- 支持梯度累积、混合精度训练等高级训练特性
- 使用余弦退火学习率调度策略

### 4. 模型推理与部署
- 训练完成的模型已上传至Kaggle平台
- 可直接下载使用微调后的模型进行推理

## 项目结构

```
Finetuning_bge/
├── code/
│   ├── bge_data_prepare.py    # 数据预处理和正负样本构造
│   ├── bge_dataset.py          # 数据集加载和处理
│   ├── bge_model.py            # 模型加载
│   ├── bge_train.py            # 模型训练
│   ├── generate_response.py    # 使用LLM生成误解
│   ├── conf_bge.yaml           # 配置文件
│   ├── bge_infer.ipynb         # 推理示例
│   └── hmy.ipynb               # 实验笔记
├── competitions_data/
│   ├── train.csv               # 原始训练数据
│   ├── misconception_mapping.csv  # 误解映射表
│   ├── df_process.parquet      # 处理后的数据
│   ├── output.parquet          # LLM生成的误解数据
│   └── train_exploded.parquet  # 展开的训练数据
└── README.md
```

## 快速开始

### 环境依赖

```bash
pip install sentence-transformers
pip install polars pandas numpy
pip install omegaconf
pip install scikit-learn
pip install datasets
```

### 配置文件说明

配置文件位于 `code/conf_bge.yaml`，主要参数包括：

```yaml
# 模型配置
MODEL_NAME: "BAAI/bge-large-en-v1.5"
LLM_MODEL: "Meta-Llama-3.1-8B-Instruct-AWQ-INT4"

# 训练参数
EPOCH: 4
LR: 2e-05
BS: 16
GRAD_ACC_STEP: 8
WEIGHT_DECAY: 0.01
WARMUP_RATIO: 0.1

# 检索参数
RETRIEVE_NUM: 25

# 路径配置
DATA_PATH: "../competitions_data"
OUTPUT_PATH: "../model_output"
MODEL_OUTPUT_PATH: "../model_output/trained_model"
```

### 运行步骤

#### 步骤1：数据准备与样本构造

```bash
python bge_data_prepare.py --config_path conf_bge.yaml
```

此步骤将完成：
- 加载原始训练数据和误解映射表
- 使用预训练BGE模型进行检索，获取每个错误选项的top-25相似误解
- 构造包含anchor、positive、negative的训练样本
- 生成 `train_exploded.parquet` 文件

#### 步骤2：模型训练

```bash
python bge_train.py --config_path conf_bge.yaml
```

此步骤将完成：
- 加载训练数据
- 初始化BGE模型和训练器
- 使用MultipleNegativesRankingLoss进行训练
- 保存微调后的模型到指定路径

### 训练特性

- **批次采样策略**：使用 `NO_DUPLICATES` 策略，确保同一批次内无重复样本
- **混合精度训练**：启用FP16以加速训练
- **学习率调度**：采用余弦退火策略（cosine_with_restarts）
- **模型检查点**：每10%训练步数保存一次，最多保留2个检查点
- **梯度累积**：支持梯度累积以模拟更大的批次大小

## 数据格式

### 输入数据

1. **train.csv**：包含题目信息、选项、正确答案和误解ID
2. **misconception_mapping.csv**：误解ID到误解描述的映射表
3. **output.parquet**：LLM生成的误解描述

### 训练数据格式

训练数据中每条样本包含以下字段：
- `FullText`：包含构造名称、问题文本、答案文本和误解的完整文本
- `GroundTruthMisconception`：真实的误解概念（positive）
- `PredictMisconception`：检索到的候选误解概念（可能是negative）

示例：
```
FullText:
    Constructing Linear Equations
    What is the slope of the line y = 2x + 3?
    Answer: -2
    Misconception: Confuses the sign of the slope

GroundTruthMisconception: Confuses the sign of the slope
PredictMisconception: Believes the slope is always positive
```

## 模型下载

微调后的模型已上传至Kaggle：

```bash
kaggle datasets download mengyuhao/bge-embedding-model
```

## 性能优化建议

1. **增加训练轮数**：根据验证集表现调整EPOCH参数
2. **调整检索数量**：修改RETRIEVE_NUM参数以平衡正负样本比例
3. **学习率调优**：尝试不同的学习率和warmup比例
4. **数据增强**：可以尝试生成更多高质量的误解描述

## 注意事项

- 训练需要GPU支持，建议使用至少16GB显存的GPU
- 数据预处理步骤可能需要较长时间，取决于LLM生成速度
- 确保所有数据文件路径正确配置在yaml文件中

## 相关资源

- BGE模型：[BAAI/bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5)
- Sentence Transformers库：[https://www.sbert.net/](https://www.sbert.net/)
- Kaggle竞赛：eedi-mining-misconceptions-in-mathematics

## 许可证

本项目仅供学习和研究使用。

## 作者

Hao Mengyu

## 更新日志

- **Version 2**：优化数据预处理流程，改进训练策略
