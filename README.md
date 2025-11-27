# 高中数学助教 Agent

一个基于 LangChain 的智能助教系统，支持题目答疑、知识点讲解和试卷分析。

## 功能特性

1. **题目答疑**：支持拍照或文字输入题目，提供详细解答、知识点标注和例题
2. **知识点讲解**：输入知识点，获得详细讲解和配套例题
3. **试卷分析**：上传试卷，获得逐题讲解、知识点总结和风格化新试卷生成

## 项目结构

```
demo/
├── src/
│   ├── data_processing/    # 数据处理模块
│   ├── agents/             # Agent 核心逻辑
│   ├── tools/              # 工具函数
│   └── utils/              # 工具函数
├── data/
│   ├── raw/                # 原始数据（教材、试卷等）
│   └── processed/          # 处理后的数据
├── vectorstore/            # 向量数据库存储
├── scripts/                # 脚本文件
└── tests/                  # 测试文件
```

## 安装

```bash
# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env 文件，填入你的 OpenAI API Key
```

## 使用

### 数据处理

```bash
# 处理教材PDF
python scripts/ingest_documents.py --input data/raw/textbook.pdf

# 处理试卷图片
python scripts/ingest_exam.py --input data/raw/exam.jpg
```

## 开发计划

- [x] 数据处理模块
- [ ] Agent 核心逻辑
- [ ] 题目答疑功能
- [ ] 知识点讲解功能
- [ ] 试卷分析功能
- [ ] Web 界面

