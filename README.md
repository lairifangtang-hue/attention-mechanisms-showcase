# Attention Mechanisms: From Basics to SOTA 🚀

本项目集合了五个基于 **Attention (注意力机制)** 的经典深度学习项目。旨在通过实际代码实现，帮助开发者深入理解 Transformer 架构及其变体在多模态、计算机视觉、自然语言处理和时间序列预测中的核心魅力。

---

## 📂 项目概览

| 项目名称 | 核心机制 | 任务描述 | 关键点 |
| :--- | :--- | :--- | :--- |
| **1. Image Captioning** | Cross-Attention | 给图片写描述 | 理解 Q(Text) 与 K,V(Image) 的交互 |
| **2. Image Inpainting (MAE)** | Self-Attention | 图片填空/还原 | 理解上下文重建与 Masked Autoencoder |
| **3. Image Generation (iGPT)** | Causal Attention | 像素级序列生成 | 理解因果掩码与自回归生成 |
| **4. Style Transfer (SAN)** | Style Attention | 局部感知风格迁移 | 利用相似度矩阵实现精准风格对齐 |
| **5. Time Series (Informer)** | ProbSparse Attention | 长序列时间序列预测 | 理解全局感受野对周期性规律的捕捉 |

---

## 🛠️ 快速开始

### 1. 环境配置
推荐使用 Python 3.9+ 和 PyTorch 2.0+。
```bash
git clone https://github.com/your-username/attention-projects.git
cd attention-projects
pip install torch torchvision timm pandas matplotlib
```

### 2. 运行示例
每个子目录下均包含核心模型定义 `model.py`。

#### [Project 1: Image Captioning](./image_captioning)
- **核心逻辑**：Decoder 中的 Cross-Attention 层。
- **可视化**：生成单词时，通过 Attention Map 查看模型在“看”图片的哪个区域。

#### [Project 2: Image Inpainting](./image_inpainting)
- **核心逻辑**：Vision Transformer (ViT) 加上随机 Mask。
- **硬核点**：模型通过剩余的 25% 像素“脑补”出完整的图像。

#### [Project 3: Image Generation](./image_generation)
- **核心逻辑**：将图片展平为序列，使用 GPT-2 架构预测下一个像素。
- **趣味性**：观察模型如何像写小说一样一行行“画”出数字。

#### [Project 4: Style Transfer](./image_transfer)
- **核心逻辑**：计算内容图 $Q$ 与风格图 $K, V$ 的注意力，实现局部风格化。

#### [Project 5: Time Series](./time_series)
- **核心逻辑**：使用 Informer 架构处理长依赖数据，避免 RNN 的遗忘问题。

---

## 🧠 深度解析：为什么是 Attention？

1. **Where to look (关注力)**：Attention 允许模型在处理当前任务时，动态地选择输入中最相关的部分。
2. **Context (上下文建模)**：相比 CNN 的局部感受野，Attention 具有 **Global Receptive Field**，能瞬间连接序列中任意两个位置。
3. **Inductive Bias (归纳偏置)**：Transformer 减少了对空间结构的先验假设，使其在海量数据下具有更强的表达上限。

---

## 📜 许可证
MIT License. 欢迎学习与引用。
