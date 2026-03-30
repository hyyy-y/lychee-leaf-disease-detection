# Lychee Leaf Disease Detection Project / 荔枝叶片病害检测项目

[English](#english) | [中文](#chinese)

---

<a name="english"></a>

## English

### Overview

This project is a YOLOv8-based object detection system for lychee leaf disease identification. It aims to automatically recognize and classify various diseases on lychee leaves through computer vision technology, providing intelligent disease diagnosis support for lychee cultivation.

### Directory Structure

```
lychee/
│
├── dataset/                         # Main dataset directory (~10k augmented images)
│   ├── data.yaml                    # YOLO dataset configuration
│   ├── data_augmentation.py         # Data augmentation script
│   ├── train/                       # Training set
│   │   ├── images/                  # Training images
│   │   ├── labels/                  # YOLO format label files
│   │   └── labels.cache             # Label cache file
│   ├── valid/                       # Validation set
│   │   ├── images/
│   │   └── labels/
│   └── test/                        # Test set
│       ├── images/
│       └── labels/
│
├── train_output/                    # Training output directory
│   ├── weights/                     # Model weight files
│   │   ├── best.pt                  # Best model weights (6.26MB)
│   │   └── last.pt                  # Last epoch model weights
│   ├── results.csv                  # Training metrics log
│   ├── args.yaml                    # Training parameters config
│   ├── results.png                  # Training curves visualization
│   ├── confusion_matrix.png         # Confusion matrix
│   ├── confusion_matrix_normalized.png  # Normalized confusion matrix
│   ├── BoxPR_curve.png              # PR curve
│   ├── BoxF1_curve.png              # F1 curve
│   ├── BoxP_curve.png               # Precision curve
│   ├── BoxR_curve.png               # Recall curve
│   ├── labels.jpg                   # Label distribution statistics
│   ├── train_batch*.jpg             # Training batch samples visualization
│   ├── val_batch*_labels.jpg        # Validation set ground truth visualization
│   └── val_batch*_pred.jpg          # Validation set prediction visualization
│
├── ultralytics-main/                # Ultralytics YOLOv8 source library
│
├── screenshot.png                   # Project screenshot
├── README.md                        # Project documentation
└── .gitignore                       # Git ignore configuration
```

### Dataset Description

#### Dataset Configuration (data.yaml)

```yaml
train: ../train/images    # Training set images path
val: ../valid/images      # Validation set images path
test: ../test/images      # Test set images path

nc: 7                     # Number of Classes
names:                    # Class names list
  - 'lychee Curl_Leaf'        # 0: Leaf curl disease
  - 'lychee Deficiency_Leaf'  # 1: Nutrient deficiency leaf
  - 'lychee Felt_Leaf'        # 2: Felt disease leaf
  - 'lychee Fungal_Leaf_Spot' # 3: Fungal leaf spot
  - 'lychee Healthy_Leaf'     # 4: Healthy leaf
  - 'lychee Leaf_Blight'      # 5: Leaf blight
  - 'lychee Leaf_Gall'        # 6: Leaf gall disease
```

#### Disease Categories

| Class ID | Name | Description |
|:--------:|:----:|:------------|
| 0 | Curl_Leaf | Leaf edges curl and deform, caused by viral infection or pests |
| 1 | Deficiency_Leaf | Leaf discoloration and deformity due to nutrient deficiency |
| 2 | Felt_Leaf | Felt-like layer on leaf surface, caused by fungi or mites |
| 3 | Fungal_Leaf_Spot | Circular or irregular spots on leaves, caused by fungal infection |
| 4 | Healthy_Leaf | Normal leaves without disease symptoms |
| 5 | Leaf_Blight | Local or whole leaf necrosis and browning |
| 6 | Leaf_Gall | Gall-like protrusions on leaves, caused by insects or pathogens |

#### Label Format

Labels use YOLO format. Each image corresponds to a `.txt` file:

```
<class_id> <x_center> <y_center> <width> <height>
```

### Data Augmentation

Augmentation factor: **8x** (each original image generates 7 augmented images)

| Method | Function | Parameter Range | Description |
|:------:|:--------:|:---------------:|:------------|
| Flip | `flip()` | Horizontal | Increase spatial diversity |
| Rotate | `rotate()` | ±30° | Simulate different shooting angles |
| Brightness | `adjust_brightness()` | 0.5~1.5x | Simulate different lighting conditions |
| Zoom | `zoom()` | 0.8~1.2x | Simulate different shooting distances |
| Shear | `shear()` | ±0.2 | Increase geometric deformation diversity |
| Shift | `shift()` | ±20 pixels | Simulate different shooting positions |

### Training Configuration

| Parameter | Value | Description |
|:---------:|:-----:|:------------|
| `model` | yolov8n.pt | YOLOv8 Nano version |
| `epochs` | 100 | Training epochs |
| `batch` | 16 | Images per batch |
| `imgsz` | 640 | Input image size |
| `device` | 0 | GPU 0 |
| `lr0` | 0.01 | Initial learning rate |
| `pretrained` | True | Use pretrained weights |

### Training Results (Epoch 100)

| Metric | Value | Description |
|:------:|:-----:|:------------|
| **Precision** | 97.94% | True positives among predicted positives |
| **Recall** | 98.78% | True positives detected among actual positives |
| **mAP@50** | 99.05% | Average precision at IoU threshold 0.5 |
| **mAP@50-95** | 61.70% | Average precision at IoU thresholds 0.5~0.95 |

### Usage

```python
from ultralytics import YOLO

# Load trained model
model = YOLO('train_output/weights/best.pt')

# Predict single image
results = model.predict('test_image.jpg', save=True)

# Real-time video detection
results = model.predict(source=0, show=True)
```

### Raspberry Pi 4B Deployment

#### Exported Model Formats

| Format | File | Size | Recommended |
|:------:|:----:|:----:|:-----------:|
| ONNX | `best.onnx` | 11.7 MB | **Yes** |
| TorchScript | `best.torchscript` | 11.9 MB | Yes |
| PyTorch | `best.pt` | 6.0 MB | No (slow) |

#### Quick Start on Raspberry Pi

```bash
# 1. Install dependencies
pip install onnxruntime opencv-python numpy

# 2. Copy model to Raspberry Pi
scp train_output/weights/best.onnx pi@raspberrypi:~/

# 3. Copy inference script
scp train_output/raspberry_pi_inference.py pi@raspberrypi:~/

# 4. Run detection
python raspberry_pi_inference.py
```

#### Performance Tips

- Use `img_size=320` for faster inference (recommended for Pi 4B)
- Disable GUI output for headless mode
- Use USB 3.0 camera for better performance
- Expected FPS: ~3-5 FPS with 320x320 input

### Dependencies

```
ultralytics>=8.0.0
opencv-python>=4.8.0
numpy>=1.24.0
torch>=2.0.0
```

---

<a name="chinese"></a>

## 中文

### 项目概述

本项目是一个基于 YOLOv8 的荔枝叶片病害目标检测系统，旨在通过计算机视觉技术自动识别和分类荔枝叶片的各类病害，为荔枝种植提供智能化的病害诊断支持。

### 目录结构

```
lychee/
│
├── dataset/                         # 主数据集目录（约1万张增强后图片）
│   ├── data.yaml                    # YOLO数据集配置文件
│   ├── data_augmentation.py         # 数据增强脚本
│   ├── train/                       # 训练集
│   │   ├── images/                  # 训练图片
│   │   ├── labels/                  # YOLO格式标签文件
│   │   └── labels.cache             # 标签缓存文件
│   ├── valid/                       # 验证集
│   │   ├── images/
│   │   └── labels/
│   └── test/                        # 测试集
│       ├── images/
│       └── labels/
│
├── train_output/                    # 训练输出目录
│   ├── weights/                     # 模型权重文件
│   │   ├── best.pt                  # 最佳模型权重 (6.26MB)
│   │   └── last.pt                  # 最后一轮模型权重
│   ├── results.csv                  # 训练过程指标记录
│   ├── args.yaml                    # 训练参数配置
│   ├── results.png                  # 训练曲线可视化图
│   ├── confusion_matrix.png         # 混淆矩阵图
│   ├── confusion_matrix_normalized.png  # 归一化混淆矩阵
│   ├── BoxPR_curve.png              # PR曲线图
│   ├── BoxF1_curve.png              # F1曲线图
│   ├── BoxP_curve.png               # Precision曲线图
│   ├── BoxR_curve.png               # Recall曲线图
│   ├── labels.jpg                   # 标签分布统计图
│   ├── train_batch*.jpg             # 训练批次样本可视化
│   ├── val_batch*_labels.jpg        # 验证集真实标签可视化
│   └── val_batch*_pred.jpg          # 验证集预测结果可视化
│
├── ultralytics-main/                # Ultralytics YOLOv8 源码库
│
├── screenshot.png                   # 项目截图
├── README.md                        # 项目文档
└── .gitignore                       # Git忽略配置
```

### 数据集说明

#### 数据集配置文件 (data.yaml)

```yaml
train: ../train/images    # 训练集图片路径
val: ../valid/images      # 验证集图片路径
test: ../test/images      # 测试集图片路径

nc: 7                     # 类别数量 (Number of Classes)
names:                    # 类别名称列表
  - 'lychee Curl_Leaf'        # 0: 卷叶病
  - 'lychee Deficiency_Leaf'  # 1: 缺素症叶片
  - 'lychee Felt_Leaf'        # 2: 毛毡病叶片
  - 'lychee Fungal_Leaf_Spot' # 3: 真菌性叶斑病
  - 'lychee Healthy_Leaf'     # 4: 健康叶片
  - 'lychee Leaf_Blight'      # 5: 叶枯病
  - 'lychee Leaf_Gall'        # 6: 叶瘿病
```

#### 病害类别详解

| 类别ID | 英文名称 | 中文名称 | 病害描述 |
|:------:|:--------:|:--------:|:--------|
| 0 | Curl_Leaf | 卷叶病 | 叶片边缘卷曲、变形，可能由病毒感染或虫害引起 |
| 1 | Deficiency_Leaf | 缺素症叶片 | 因缺乏氮、磷、钾等营养元素导致的叶片变色、畸形 |
| 2 | Felt_Leaf | 毛毡病 | 叶片表面出现毛毡状绒毛层，由真菌或螨类引起 |
| 3 | Fungal_Leaf_Spot | 真菌性叶斑病 | 叶片出现圆形或不规则斑点，由真菌感染引起 |
| 4 | Healthy_Leaf | 健康叶片 | 无病害症状的正常叶片 |
| 5 | Leaf_Blight | 叶枯病 | 叶片局部或整体枯死、变褐，由真菌或细菌引起 |
| 6 | Leaf_Gall | 叶瘿病 | 叶片形成瘤状突起（叶瘿），常由昆虫或病原体引起 |

#### 标签格式

标签文件采用 YOLO 格式，每张图片对应一个 `.txt` 文件：

```
<class_id> <x_center> <y_center> <width> <height>
```

- `class_id`: 类别编号 (0-6)
- `x_center`: 边界框中心点X坐标 (归一化值，0~1)
- `y_center`: 边界框中心点Y坐标 (归一化值，0~1)
- `width`: 边界框宽度 (归一化值，0~1)
- `height`: 边界框高度 (归一化值，0~1)

### 数据增强方法

增强倍数设置为 **8倍**，即每张原始图片生成7张增强图片，使数据集规模扩大至约1万张。

| 方法名称 | 函数 | 参数范围 | 作用说明 |
|:--------:|:----:|:--------:|:--------|
| 翻转 | `flip()` | 水平翻转 | 增加样本的空间多样性 |
| 旋转 | `rotate()` | ±30° 随机角度 | 模拟不同拍摄角度 |
| 亮度调整 | `adjust_brightness()` | 0.5~1.5 倍 | 模拟不同光照条件 |
| 缩放 | `zoom()` | 0.8~1.2 倍 | 模拟不同拍摄距离 |
| 剪切变换 | `shear()` | ±0.2 剪切因子 | 增加几何变形多样性 |
| 平移 | `shift()` | ±20 像素 | 模拟不同拍摄位置 |

### 模型训练配置

| 参数 | 值 | 说明 |
|:----:|:--:|:----|
| `model` | yolov8n.pt | 使用YOLOv8 Nano版本，最小最快的模型 |
| `epochs` | 100 | 训练轮数 |
| `batch` | 16 | 每批次图片数量 |
| `imgsz` | 640 | 输入图片尺寸 (640×640) |
| `device` | 0 | 使用GPU 0进行训练 |
| `lr0` | 0.01 | 初始学习率 |
| `pretrained` | True | 使用预训练权重 |

### 训练结果分析 (第100轮)

| 指标 | 值 | 说明 |
|:----:|:--:|:----|
| **Precision (精确率)** | 97.94% | 预测为正样本中实际为正的比例 |
| **Recall (召回率)** | 98.78% | 实际正样本中被正确预测的比例 |
| **mAP@50** | 99.05% | IoU阈值0.5时的平均精度 |
| **mAP@50-95** | 61.70% | IoU阈值0.5~0.95的平均精度 |

### 模型使用示例

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('train_output/weights/best.pt')

# 对单张图片进行预测
results = model.predict('test_image.jpg', save=True)

# 实时视频检测
results = model.predict(source=0, show=True)  # source=0 表示摄像头

# 查看预测结果
for result in results:
    boxes = result.boxes  # 边界框
    for box in boxes:
        cls_id = int(box.cls[0])       # 类别ID
        conf = float(box.conf[0])      # 置信度
        class_name = result.names[cls_id]  # 类别名称
        print(f"检测到: {class_name}, 置信度: {conf:.2f}")
```

### 树莓派4B部署

#### 导出的模型格式

| 格式 | 文件 | 大小 | 推荐 |
|:----:|:----:|:----:|:----:|
| ONNX | `best.onnx` | 11.7 MB | **推荐** |
| TorchScript | `best.torchscript` | 11.9 MB | 可用 |
| PyTorch | `best.pt` | 6.0 MB | 不推荐（较慢） |

#### 树莓派快速部署

```bash
# 1. 安装依赖
pip install onnxruntime opencv-python numpy

# 2. 复制模型到树莓派
scp train_output/weights/best.onnx pi@raspberrypi:~/

# 3. 复制推理脚本
scp train_output/raspberry_pi_inference.py pi@raspberrypi:~/

# 4. 运行检测
python raspberry_pi_inference.py
```

#### 性能建议

- 使用 `img_size=320` 可获得更快推理速度（推荐用于树莓派4B）
- 无显示器模式建议禁用GUI输出
- 使用USB 3.0摄像头可获得更好性能
- 预期帧率：320x320输入约 3-5 FPS

### 依赖环境

```
ultralytics>=8.0.0
opencv-python>=4.8.0
numpy>=1.24.0
torch>=2.0.0
```

---

## References / 参考资料

- [Ultralytics YOLOv8 Official Docs / 官方文档](https://docs.ultralytics.com/)
- [YOLOv8 GitHub](https://github.com/ultralytics/ultralytics)

---

## Timeline / 项目时间线

| Date / 日期 | Event / 事件 |
|:-----------:|:------------:|
| 2026-03-30 | Created data augmentation script / 创建数据增强脚本 |
| 2026-03-30 | Completed dataset augmentation (~10k images) / 完成数据集增强 |
| 2026-03-30 | Started YOLOv8n training / 启动YOLOv8n训练 |
| 2026-03-30 | Completed 100 epochs, obtained best model / 完成100轮训练 |

---

*Document generated: 2026-03-30 / 文档生成日期: 2026-03-30*