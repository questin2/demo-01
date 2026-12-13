"""
Gradio Web原型：
- 胸片拖拽上传
- 多标签分类结果展示
- Grad-CAM热力图叠加显示
- 诊断理由文本输出
"""

import os
import argparse
import torch
import numpy as np
from PIL import Image
import gradio as gr

from dataset import CXRMultimodalDataset, LABEL_COLS, get_image_transform
from models import VisionEncoder, build_text_backbone, LateFusionModel, EarlyFusionModel
from explain import generate_gradcam, rule_based_reasoning


class DiagnosisApp:
    def __init__(self, model_path, fusion_type="late", text_model="Qwen/Qwen2.5-1.5B-Instruct", lora_rank=8):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fusion_type = fusion_type

        # 加载模型
        print("正在加载模型...")
        self.vision_encoder = VisionEncoder().to(self.device)
        self.text_backbone, self.tokenizer = build_text_backbone(text_model, use_4bit=True, lora_rank=lora_rank)
        text_hidden_dim = self.text_backbone.config.hidden_size

        if fusion_type == "late":
            self.model = LateFusionModel(self.vision_encoder, self.text_backbone, text_hidden_dim).to(self.device)
        else:
            self.model = EarlyFusionModel(self.vision_encoder, self.text_backbone, text_hidden_dim).to(self.device)

        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"加载模型: {model_path}")
        else:
            print(f"警告: 模型路径不存在 {model_path}，使用随机初始化")

        self.model.eval()
        self.transform = get_image_transform(image_size=224, train=False)

    def predict(self, image_pil, findings_text=""):
        """
        对上传的胸片进行多标签分类和可解释性分析
        Args:
            image_pil: PIL.Image
            findings_text: 可选的临床发现文本
        Returns:
            classification_results: 分类结果表格
            cam_image: Grad-CAM热力图
            reasoning: 诊断理由文本
        """
        if image_pil is None:
            return None, None, "请先上传胸片图像"

        # 图像预处理
        image = image_pil.convert("RGB")
        image_tensor = self.transform(image)

        # 文本预处理（如果没有提供文本，使用空字符串）
        if not findings_text:
            findings_text = "No findings provided."

        tokenized = self.tokenizer(
            findings_text,
            padding="max_length",
            truncation=True,
            max_length=192,
            return_tensors="pt",
        )
        input_ids = tokenized["input_ids"].squeeze(0)
        attention_mask = tokenized["attention_mask"].squeeze(0)

        # 推理
        with torch.no_grad():
            images_batch = image_tensor.unsqueeze(0).to(self.device)
            input_ids_batch = input_ids.unsqueeze(0).to(self.device)
            attention_mask_batch = attention_mask.unsqueeze(0).to(self.device)

            logits = self.model(images_batch, input_ids_batch, attention_mask_batch)
            probs = torch.sigmoid(logits).cpu().numpy()[0]

        # 构建分类结果
        results = []
        for i, label in enumerate(LABEL_COLS):
            prob = float(probs[i])
            status = "阳性" if prob > 0.5 else "阴性"
            results.append({
                "异常类别": label,
                "预测概率": f"{prob:.4f}",
                "诊断结果": status,
            })

        # 对结果按概率排序
        results.sort(key=lambda x: float(x["预测概率"]), reverse=True)

        # 生成Grad-CAM（对概率最高的阳性类别）
        cam_image = None
        positive_indices = [i for i, p in enumerate(probs) if p > 0.5]
        if positive_indices:
            # 对概率最高的阳性类别生成CAM
            target_idx = max(positive_indices, key=lambda i: probs[i])
            try:
                cam_img_np, _ = generate_gradcam(
                    self.model,
                    image_tensor,
                    input_ids,
                    attention_mask,
                    target_idx,
                    fusion_type=self.fusion_type,
                    device=self.device,
                )
                cam_image = Image.fromarray(cam_img_np)
            except Exception as e:
                print(f"Grad-CAM生成失败: {e}")
                cam_image = None

        # 生成诊断理由
        reasoning = rule_based_reasoning(findings_text, "")

        return results, cam_image, reasoning


def create_interface(app):
    """创建Gradio界面"""

    with gr.Blocks(title="胸部X光多模态辅助诊断系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 胸部X光多模态辅助诊断系统

        上传胸部X光片，系统将自动分析并输出多标签分类结果、Grad-CAM可解释性热力图及诊断理由。

        **支持的异常检测**：心影增大、胸腔积液、肺浸润、肺不张、气胸、肺水肿、肺炎、肺结节
        """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 输入")
                image_input = gr.Image(
                    type="pil",
                    label="上传胸片图像",
                    image_mode="RGB",
                )
                text_input = gr.Textbox(
                    label="临床发现 (可选)",
                    placeholder="请输入放射科报告 findings...",
                    lines=4,
                )
                submit_btn = gr.Button("开始诊断", variant="primary")

            with gr.Column(scale=2):
                gr.Markdown("### 诊断结果")
                results_output = gr.Dataframe(
                    headers=["异常类别", "预测概率", "诊断结果"],
                    label="多标签分类结果",
                )

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Grad-CAM 热力图")
                        cam_output = gr.Image(
                            type="pil",
                            label="类别判别性热力图",
                        )
                    with gr.Column():
                        gr.Markdown("### 诊断理由")
                        reasoning_output = gr.Textbox(
                            label="结构化诊断理由",
                            lines=8,
                        )

        # 示例
        gr.Examples(
            examples=[
                [None, "The cardiac silhouette is enlarged. There is a moderate right pleural effusion."],
                [None, "The lungs are clear without focal consolidation, pneumothorax, or pleural effusion."],
            ],
            inputs=[image_input, text_input],
            label="文本示例",
        )

        submit_btn.click(
            fn=app.predict,
            inputs=[image_input, text_input],
            outputs=[results_output, cam_output, reasoning_output],
        )

        gr.Markdown("""
        ---
        **免责声明**：本系统仅供学术研究使用，诊断结果不能替代专业医生的临床判断。
        """)

    return demo


def main(args):
    app = DiagnosisApp(
        model_path=args.model_path,
        fusion_type=args.fusion_type,
        text_model=args.text_model,
        lora_rank=args.lora_rank,
    )
    demo = create_interface(app)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="模型权重路径")
    parser.add_argument("--fusion_type", type=str, choices=["early", "late"], default="late")
    parser.add_argument("--text_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="生成公开链接")
    args = parser.parse_args()

    main(args)
