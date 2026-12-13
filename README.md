# CXR 诊断系统 - 胸部X光多模态辅助诊断平台

> 基于 BiomedCLIP + Qwen2.5 + LoRA 的双模态融合诊断模型，系统对比早期融合与晚期融合策略

> 📌 **公开仓库说明**：本仓库为毕业设计项目的**代码与成果开源版本**，仅包含源代码、模型定义、设计图、工程配置、论文文档与轻量实验结果。出于体积与隐私考虑，**模型权重（约 40GB）与原始数据集（约 13.5GB）未随仓库发布**，获取与复现方式见 [大文件与数据说明](#大文件与数据说明)。

## 免责声明

**本系统仅供学术研究/毕业设计演示使用，预测结果不能作为临床诊断依据。**

## 项目简介

这是一个胸部X光（CXR）多标签分类诊断系统，能够同时检测9种胸部异常类别：

| 疾病 | 英文名称 | 阳性占比 |
|------|---------|---------|
| 心影增大 | cardiomegaly | 8.0% |
| 胸腔积液 | effusion | 3.9% |
| 肺炎 | pneumonia | 14.0% |
| 肺浸润 | infiltration | 10.0% |
| 气胸 | pneumothorax | 0.8% |
| 肺结节 | nodule | 3.3% |
| 肺水肿 | edema | 0.9% |
| 肺不张 | atelectasis | 7.8% |
| 正常 | no_finding | 71.7% |

## 技术架构

```
┌─────────────────────────────────────────────────────┐
│                    Vue 3 前端                        │
│            (Element Plus / Axios / TypeScript)       │
└──────────────────┬──────────────────┬───────────────┘
                   │                │
        Vite Proxy              Vite Proxy
        /api/diagnosis          /api
        → :8000                 → :8080
                   │                │
┌──────────────────▼────────┐ ┌─────▼──────────────────────┐
│   Python FastAPI 后端      │ │   Spring Boot 后端         │
│   (推理引擎 + LLM)         │ │   (应用层/BFF)             │
│                           │ │                            │
│  - PyTorch 模型推理        │ │  - 患者管理                 │
│  - Qwen2.5 LoRA 解释生成   │ │  - 诊断记录持久化           │
│  - 阈值动态调整             │ │  - MinIO 文件存储           │
│  - AI 对话                 │ │  - Redis 缓存               │
└───────────────────────────┘ └────────────────────────────┘
                                    │
                         ┌──────────┴──────────┐
                         │                     │
                    MySQL 8.0            MinIO
                    (数据存储)           (对象存储)
```

### 核心组件

| 组件 | 技术栈 | 端口 | 说明 |
|------|--------|------|------|
| Vue 3 前端 | Vue 3 + Element Plus + TypeScript | 5173 | 用户界面 |
| Python 推理后端 | FastAPI + PyTorch + Qwen2.5 | 8000 | 模型推理 + AI对话 |
| Spring Boot 后端 | Spring Boot 3.2 + MyBatis-Plus | 8080 | 应用层/数据管理 |
| MySQL | MySQL 8.0 | 3306 | 关系型数据库 |
| MinIO | MinIO | 9000/9001 | 对象存储 |
| Redis | Redis 7 | 6379 | 缓存 |

## 快速开始

### 环境要求

- JDK 21+
- Python 3.11+
- Node.js 18+
- Maven 3.9+
- Docker & Docker Compose

### 1. 启动基础设施

```bash
# 复制环境变量配置
cp .env.example .env
# 编辑 .env，设置强密码和密钥

# 启动 MySQL、MinIO、Redis
docker-compose up -d
```

### 2. 初始化数据库

```bash
# MySQL 会自动执行 schema.sql 初始化表结构
```

### 3. 启动 Python 推理后端

```bash
cd backend
uv venv
uv pip install -r requirements.txt  # 如使用 uv
# 或: pip install -r requirements.txt

# 启动服务（需先准备好模型权重，见下文）
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 4. 启动 Spring Boot 后端

```bash
cd spring-boot-backend
mvn spring-boot:run
```

### 5. 启动 Vue 前端

```bash
cd vue-frontend
npm install
npm run dev
```

访问 http://localhost:5173 即可使用系统。

## Docker Compose 部署

```bash
docker-compose up -d mysql minio redis
# 然后分别启动各服务
```

## API 接口

### 诊断接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/diagnosis/predict` | 上传X光片进行诊断 |
| GET | `/api/health` | 健康检查 |

### 记录管理

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/records/page` | 分页查询诊断记录 |
| GET | `/api/records/{id}` | 获取单条记录详情 |
| DELETE | `/api/records/{id}` | 删除诊断记录 |

### 患者管理

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/patients/page` | 分页查询患者列表 |
| POST | `/api/patients` | 创建患者 |
| PUT | `/api/patients/{id}` | 更新患者信息 |
| DELETE | `/api/patients/{id}` | 删除患者 |

### AI 对话

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/chat/` | AI辅助诊断对话 |

### LLM 配置

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/llm/config` | 获取LLM配置 |
| POST | `/api/llm/config` | 更新LLM配置 |

### 阈值管理

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/thresholds` | 获取当前阈值 |
| POST | `/api/thresholds` | 更新阈值 |
| POST | `/api/thresholds/reset` | 重置阈值为默认值 |

## 配置文件

### Python 后端环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MODEL_PATH` | `outputs/.../best_model_auc.pt` | 模型权重路径（AUC最优模型, Exp-3） |
| `THRESHOLD_PATH` | `outputs/.../app_thresholds.json` | 阈值配置路径 |
| `TEXT_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | 文本模型名称 |
| `FUSION_TYPE` | `late` | 融合策略: `late`(晚期融合) 或 `early`(早期融合) |
| `LORA_RANK` | `8` | LoRA秩 |
| `DEVICE` | `cuda` | 推理设备 |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | CORS允许的来源 |
| `DEEPSEEK_API_KEY` | - | DeepSeek API密钥 |
| `OPENAI_API_KEY` | - | OpenAI API密钥 |
| `QWEN_API_KEY` | - | 通义千问API密钥 |

### Spring Boot 配置

所有敏感配置通过环境变量注入，详见 `.env.example`。

## 大文件与数据说明

本仓库刻意**不包含**以下大体积文件（超出 GitHub 单文件 100MB 限制，且涉及隐私/版权），以保证仓库轻量、可克隆、便于后期结构升级：

| 内容 | 原体积 | 是否入库 | 获取方式 |
|------|--------|---------|---------|
| 模型权重 `*.pt` / `*.pth`（多组消融实验） | 约 40 GB | ❌ 未入库 | 按 `files/train.py` / `files/train_v2.py` 用下方数据集本地训练复现；训练结果 JSON 与图表已随仓库提供，可对账 |
| 原始数据集压缩包 `数据集/archive.zip` | 约 13.5 GB | ❌ 未入库 | 使用 IU X-Ray（Indiana University Chest X-Ray）公开数据集，官方渠道申请下载 |
| 标签数据 `data/*.csv` | 约 9 MB | ✅ 已入库 | 随仓库提供（train/val/test/metadata，仅含标签与文本字段，无患者身份信息） |
| 实验结果与图表 `outputs/**/*.json|png|csv` | 约 12 MB | ✅ 已入库 | 随仓库提供，含训练历史、阈值、AUC/F1 指标与论文配图 |

**复现训练**：数据集就绪后，参考 `files/README.md` 与各实验脚本，核心入口为：

```bash
uv run python files/train.py --fusion_type late --output_dir outputs/late_fusion
```

仓库中 `outputs/**/training_history.json`、`test_eval_results.json` 等为已发表实验的**真实结果存档**，可在不下载权重的情况下核对全部指标与图表。

## 项目结构

```
.
├── files/                    # 模型定义、训练/评估脚本（核心科研代码）
│   ├── models.py             # BiomedCLIP + LoRA 双模态融合模型
│   ├── losses.py             # 损失函数（Focal/BCE/ASL）
│   ├── dataset.py            # 数据加载
│   ├── train.py / train_v2.py# 训练入口
│   └── evaluate.py / eval_test.py / explain.py ...
├── backend/                  # Python FastAPI 推理后端
│   └── app/
│       ├── api/              # API路由（diagnosis/chat/thresholds...）
│       ├── core/             # 核心逻辑（config/inference/model_loader）
│       └── llm/              # LLM客户端
├── spring-boot-backend/      # Spring Boot 应用层
│   └── src/main/java/com/example/cxr/
│       ├── controller/ service/ entity/ dto/ config/
│       └── resources/        # application.yml / schema.sql
├── vue-frontend/             # Vue 3 前端
│   └── src/                  # api/ components/ router/ types/ styles/
├── thesis_figures/           # 论文设计图（系统架构、融合结构、ROC曲线等 29 张）
├── outputs/                  # 轻量实验结果与论文成果（JSON/图表/CSV/论文 docx）
├── data/                     # 标签数据 CSV
├── docs/                     # 论文优化与设计计划文档
├── docker-compose.yml        # 基础设施编排
└── .env.example              # 环境变量示例（不含真实密钥）
```

## 安全与隐私说明

- 所有敏感配置通过环境变量管理，禁止硬编码；`.env` 未入库，仅提供 `.env.example` 模板
- 论文作者、学号、联系方式、指导教师等个人信息已从公开文档中脱敏
- `spring-boot-backend/uploads/` 下的患者影像测试样本未入库
- 上传文件仅支持 JPEG/PNG 格式，最大 10MB
- 推理端点已通过 Spring Boot 统一暴露，无需单独鉴权（演示用途）

## 许可证

本项目仅供学术研究/毕业设计演示使用。
