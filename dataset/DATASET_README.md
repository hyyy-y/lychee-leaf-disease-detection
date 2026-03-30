# Dataset Download Guide / 数据集下载说明

[English](#english) | [中文](#chinese)

---

<a name="english"></a>

## English

### Dataset Overview

| Subset | Images | Compressed Parts | Size |
|:------:|:------:|:----------------:|:----:|
| train | 7,904 | 41 | 385.30 MB |
| valid | 2,248 | 12 | 107.68 MB |
| test | 140 | 1 | 3.15 MB |
| **Total** | **10,292** | **54** | **496.13 MB** |

### How to Extract

#### Windows
```cmd
cd dataset\compressed\train
for %f in (*.zip) do tar -xf "%f" -C ..\..\train\images\

cd ..\valid
for %f in (*.zip) do tar -xf "%f" -C ..\..\valid\images\

cd ..\test
for %f in (*.zip) do tar -xf "%f" -C ..\..\test\images\
```

Or use 7-Zip / WinRAR to extract all zip files.

#### Linux / macOS
```bash
cd dataset/compressed/train
for f in *.zip; do unzip -o "$f" -d ../../train/images/; done

cd ../valid
for f in *.zip; do unzip -o "$f" -d ../../valid/images/; done

cd ../test
for f in *.zip; do unzip -o "$f" -d ../../test/images/; done
```

#### Python
```python
import zipfile
import os

def extract_all(compressed_dir, output_dir):
    for root, dirs, files in os.walk(compressed_dir):
        for f in files:
            if f.endswith('.zip'):
                zip_path = os.path.join(root, f)
                with zipfile.ZipFile(zip_path, 'r') as z:
                    z.extractall(output_dir)
                print(f"Extracted: {f}")

extract_all('dataset/compressed/train', 'dataset/train/images')
extract_all('dataset/compressed/valid', 'dataset/valid/images')
extract_all('dataset/compressed/test', 'dataset/test/images')
```

### File Naming Convention

- `part_001.zip`, `part_002.zip`, ... - Compressed image parts
- Each file is ≤ 10 MB for easy upload/download

---

<a name="chinese"></a>

## 中文

### 数据集概览

| 子集 | 图片数 | 压缩包数 | 大小 |
|:----:|:------:|:--------:|:----:|
| train | 7,904 | 41 | 385.30 MB |
| valid | 2,248 | 12 | 107.68 MB |
| test | 140 | 1 | 3.15 MB |
| **总计** | **10,292** | **54** | **496.13 MB** |

### 解压方法

#### Windows
```cmd
cd dataset\compressed\train
for %f in (*.zip) do tar -xf "%f" -C ..\..\train\images\

cd ..\valid
for %f in (*.zip) do tar -xf "%f" -C ..\..\valid\images\

cd ..\test
for %f in (*.zip) do tar -xf "%f" -C ..\..\test\images\
```

或使用 7-Zip / WinRAR 解压所有 zip 文件。

#### Linux / macOS
```bash
cd dataset/compressed/train
for f in *.zip; do unzip -o "$f" -d ../../train/images/; done

cd ../valid
for f in *.zip; do unzip -o "$f" -d ../../valid/images/; done

cd ../test
for f in *.zip; do unzip -o "$f" -d ../../test/images/; done
```

#### Python
```python
import zipfile
import os

def extract_all(compressed_dir, output_dir):
    for root, dirs, files in os.walk(compressed_dir):
        for f in files:
            if f.endswith('.zip'):
                zip_path = os.path.join(root, f)
                with zipfile.ZipFile(zip_path, 'r') as z:
                    z.extractall(output_dir)
                print(f"已解压: {f}")

extract_all('dataset/compressed/train', 'dataset/train/images')
extract_all('dataset/compressed/valid', 'dataset/valid/images')
extract_all('dataset/compressed/test', 'dataset/test/images')
```

### 文件命名规则

- `part_001.zip`, `part_002.zip`, ... - 压缩图片分包
- 每个文件 ≤ 10 MB，便于上传/下载

---

## Directory Structure / 目录结构

```
dataset/
├── compressed/           # Compressed image packages
│   ├── train/           # 41 zip files
│   ├── valid/           # 12 zip files
│   └── test/            # 1 zip file
├── train/
│   ├── images/          # Extract images here
│   └── labels/          # YOLO format labels
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
├── data.yaml            # Dataset configuration
├── compress_dataset.py  # Compression script
└── DATASET_README.md    # This file
```

---

## Disease Categories / 病害类别

| ID | Name | 中文名 |
|:--:|:----:|:------:|
| 0 | Curl_Leaf | 卷叶病 |
| 1 | Deficiency_Leaf | 缺素症叶片 |
| 2 | Felt_Leaf | 毛毡病 |
| 3 | Fungal_Leaf_Spot | 真菌叶斑病 |
| 4 | Healthy_Leaf | 健康叶片 |
| 5 | Leaf_Blight | 叶枯病 |
| 6 | Leaf_Gall | 叶瘿病 |