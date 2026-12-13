# 胸部X光多模态辅助诊断系统（IU X-Ray / OpenI）

针对本地 8GB 显存 GPU 优化的完整项目框架，支持**早期融合**与**晚期融合**两种多模态策略对比、LoRA参数高效微调、Grad-CAM可解释性分析，以及基于Gradio的Web诊断原型。

核心策略：**冻结BiomedCLIP视觉编码器 + 轻量LLM(Qwen2.5) + QLoRA 4bit微调**

---

## 目录结构

```
multimodal_cxr_project/
├── README.md                    # 本文件
├── requirements.txt             # Python依赖
├── data_prep.py                 # 解析Open-I XML报告，生成metadata.csv及训练/验证/测试划分
├── dataset.py                   # PyTorch Dataset：图像+文本联合加载与预处理
├── models.py                    # 视觉编码器 + 文本编码器(LoRA) + 早期/晚期融合模型
├── train.py                     # 训练脚本（支持学习率调度、数据比例采样、WandB跟踪）
├── evaluate.py                  # 完整评估脚本（AUC/F1/Accuracy/Precision/Recall，宏平均+微平均）
├── explain.py                   # Grad-CAM热力图生成 + 结构化诊断理由
├── ablation_experiments.py      # 系统消融实验（数据比例、LoRA秩、融合方式对比）
├── gradio_app.py                # Gradio Web诊断界面
└── utils.py                     # 学习率调度器、训练日志、显存监控等工具函数
```

---

## 环境准备

```bash
pip install -r requirements.txt
```

> **注意**：Windows环境下 `bitsandbytes` 可能需要额外配置，若遇问题请参考 [bitsandbytes Windows安装指南](https://github.com/TimDettmers/bitsandbytes/blob/main/docs/source/installation.mdx)。

---

## 数据下载与预处理

### 1. 下载IU X-Ray数据集

```bash
# 图像（PNG格式，约3.5GB）
wget https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz
tar -xzvf NLMCXR_png.tgz -C data/images

# 报告（XML格式）
wget https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz
tar -xzvf NLMCXR_reports.tgz -C data/reports
```

> 若你已使用Kaggle/HuggingFace等其他来源的数据，只需确保图像和XML报告文件路径正确即可。

### 2. 运行预处理

```bash
python data_prep.py \
  --reports_dir data/reports/ecgen-radiology \
  --images_dir data/images \
  --output_dir data
```

输出：
- `data/metadata.csv`：全部图像-文本配对及8类弱标签
- `data/train.csv` / `data/val.csv` / `data/test.csv`：7:1:2划分

---

## 8GB显存关键配置

| 配置项 | 建议值 | 说明 |
|---|---|---|
| 视觉编码器 | BiomedCLIP ViT-B/16，**冻结** | 不计算图像编码器梯度 |
| 语言模型 | Qwen2.5-1.5B-Instruct | 4bit量化加载 (`bitsandbytes`) |
| 微调方式 | QLoRA，rank=8~16 | 只训练LoRA adapter参数 |
| batch_size | 2~4 | 配合梯度累积到有效batch=16 |
| 精度 | bf16混合精度 | `torch.cuda.amp` |
| max_seq_length | 128~192 | 报告文本不需要太长 |

**显存不足时的降级方案**：
1. 换用更小的语言模型：`Qwen/Qwen2.5-0.5B-Instruct`
2. 减小batch_size到2，增大grad_accum_steps到8
3. 只把LoRA加到 `q_proj` 和 `v_proj`
4. 启用Gradient Checkpointing（在 `build_text_backbone` 中设置）

---

## 快速开始

### Step 1: 训练晚期融合模型（推荐先跑这个，显存压力最小）

```bash
python train.py \
  --fusion_type late \
  --epochs 10 \
  --batch_size 4 \
  --grad_accum_steps 4 \
  --lora_rank 16 \
  --output_dir outputs/late_fusion
```

### Step 2: 训练早期融合模型

```bash
python train.py \
  --fusion_type early \
  --epochs 10 \
  --batch_size 2 \
  --grad_accum_steps 8 \
  --lora_rank 16 \
  --output_dir outputs/early_fusion
```

### Step 3: 评估模型

```bash
python evaluate.py \
  --model_path outputs/late_fusion/best_model.pt \
  --fusion_type late \
  --test_csv data/test.csv \
  --output_json outputs/late_fusion/eval_results.json
```

### Step 4: 生成可解释性结果

```bash
python explain.py \
  --model_path outputs/late_fusion/best_model.pt \
  --fusion_type late \
  --test_csv data/test.csv \
  --output_dir outputs/explanations
```

### Step 5: 启动Web诊断界面

```bash
python gradio_app.py \
  --model_path outputs/late_fusion/best_model.pt \
  --fusion_type late \
  --port 7860
```

然后在浏览器打开 `http://localhost:7860`

---

## 消融实验

一键运行系统消融实验（数据比例、LoRA秩、融合方式）：

```bash
python ablation_experiments.py \
  --epochs 10 \
  --batch_size 4 \
  --grad_accum_steps 4
```

实验将自动运行以下配置并生成对比图表：

| 实验 | 配置 |
|---|---|
| 数据比例消融 | 10% / 25% / 50% / 100% 训练数据 |
| LoRA秩消融 | r = 8 / 16 / 32 |
| 融合方式对比 | Early Fusion vs Late Fusion |

结果保存在：
- `outputs/ablation_results.json`
- `outputs/ablation_plots/ablation_fusion_comparison.png`
- `outputs/ablation_plots/ablation_data_ratio.png`
- `outputs/ablation_plots/ablation_lora_rank.png`

---

## 各模块详细说明

### `models.py` — 模型架构

| 类 | 功能 |
|---|---|
| `VisionEncoder` | 冻结的BiomedCLIP ViT-B/16，输出512维图像特征 |
| `build_text_backbone` | 加载Qwen2.5 + 4bit量化 + LoRA注入 |
| `LateFusionModel` | 晚期融合：图像和文本独立编码，输出层拼接后分类 |
| `EarlyFusionModel` | 早期融合：图像特征投影为视觉token，与文本token拼接后共同编码 |

**论文依据**：
- 早期融合（Parallel Pipeline）参考 *Multimodal Medical Disease Classification with LLaMA II* (arXiv:2412.01306)
- 晚期融合（Serial Pipeline）同上
- 冻结LLM + LoRA适配器参考 R2GenGPT 的 Delta Alignment 策略

### `train.py` — 训练

核心特性：
- **学习率调度**：线性Warmup + 余弦退火，warmup_ratio=0.1
- **优化器**：AdamW，lr=2e-4，weight_decay=0.01
- **混合精度**：FP16/BF16 (`torch.cuda.amp`)
- **梯度累积**：支持小batch大等效batch
- **数据比例采样**：`--data_ratio 0.5` 即可用50%数据训练
- **WandB跟踪**：`--use_wandb` 启用

### `evaluate.py` — 评估

计算指标：
- **逐类**：AUC、F1、Accuracy、Precision、Recall
- **宏平均（Macro Average）**：各类指标平均
- **微平均（Micro Average）**：所有样本展平后计算
- **效率指标**：推理延迟（ms/sample）、GPU显存占用

### `explain.py` — 可解释性

- **图像通道**：使用 `pytorch-grad-cam` 库，适配ViT的 `reshape_transform`，支持Grad-CAM/Grad-CAM++/Score-CAM
- **文本通道**：基于关键词规则生成结构化诊断理由（异常发现—位置描述—严重程度三元组）
- **典型病例可视化**：自动筛选TP/FP/FN/TN病例并生成对比图

### `gradio_app.py` — Web原型

功能：
- 拖拽上传胸片
- 实时多标签分类结果展示
- Grad-CAM热力图叠加显示
- 结构化诊断理由文本输出

---

## 训练顺序建议

1. **先跑通纯图像分类baseline**：验证数据管道无误
   ```bash
   python train.py --fusion_type late --epochs 3
   ```

2. **跑晚期融合**：显存压力最小，优先跑通
   ```bash
   python train.py --fusion_type late --epochs 10 --lora_rank 16
   ```

3. **跑早期融合**：显存压力更大，注意调小batch
   ```bash
   python train.py --fusion_type early --epochs 10 --batch_size 2 --grad_accum_steps 8
   ```

4. **运行消融实验**：对比不同配置
   ```bash
   python ablation_experiments.py --epochs 10
   ```

5. **可解释性分析**：生成Grad-CAM和诊断理由
   ```bash
   python explain.py --model_path outputs/late_fusion/best_model.pt
   ```

6. **启动Web界面**：部署演示
   ```bash
   python gradio_app.py --model_path outputs/late_fusion/best_model.pt
   ```

---

## 常见问题

**Q: 显存溢出（OOM）怎么办？**
A: 按以下顺序尝试：
1. 减小 `--batch_size` 到 2
2. 增大 `--grad_accum_steps` 到 8
3. 换用更小的语言模型：`--text_model Qwen/Qwen2.5-0.5B-Instruct`
4. 减小 `--lora_rank` 到 8
5. 在 `build_text_backbone` 中启用 `gradient_checkpointing`

**Q: BiomedCLIP加载失败？**
A: 确保网络可访问HuggingFace，或提前下载模型到本地缓存：
```python
import open_clip
open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
```

**Q: 评估时某些类别AUC无法计算？**
A: 当某个类别在验证集中只有单一标签值时（全0或全1），`roc_auc_score` 会报错。脚本已自动跳过这些情况，属于正常现象。

**Q: 如何扩展标签到14类？**
A: 修改 `data_prep.py` 中的 `FINDING_KEYWORDS` 和 `dataset.py` 中的 `LABEL_COLS`，然后重新运行数据预处理。

---

## 引用

- IU X-Ray数据集：[Open-i, National Library of Medicine](https://openi.nlm.nih.gov)
- BiomedCLIP：[Microsoft BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
- LoRA/PEFT：[HuggingFace PEFT](https://github.com/huggingface/peft)
- Grad-CAM：[pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam)
- 论文参考：
  - *Multimodal Medical Disease Classification with LLaMA II* (arXiv:2412.01306)
  - *R2GenGPT: Radiology Report Generation with Frozen LLMs* (arXiv:2309.09812)

---

## 许可证

本项目仅供学术研究使用。BiomedCLIP和Qwen模型遵循各自的使用条款。IU X-Ray数据集遵循CC BY-NC-ND 4.0许可。
