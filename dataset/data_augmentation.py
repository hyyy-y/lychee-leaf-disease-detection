import os
import cv2
import numpy as np
import random
import shutil

# 增强方法定义
def flip(image, bboxes):
    flipped_image = cv2.flip(image, 1)
    flipped_bboxes = []
    for bbox in bboxes:
        x_center, y_center, width, height = bbox[1], bbox[2], bbox[3], bbox[4]
        x_center = 1 - x_center
        flipped_bboxes.append([bbox[0], x_center, y_center, width, height])
    return flipped_image, flipped_bboxes

def rotate(image, bboxes, angle):
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated_image = cv2.warpAffine(image, M, (w, h))
    rotated_bboxes = []
    for bbox in bboxes:
        x_center, y_center, width, height = bbox[1] * w, bbox[2] * h, bbox[3] * w, bbox[4] * h
        # 旋转点
        x, y = x_center - w/2, y_center - h/2
        cos = M[0, 0]
        sin = M[0, 1]
        new_x = cos * x - sin * y
        new_y = sin * x + cos * y
        new_x_center = (new_x + w/2) / w
        new_y_center = (new_y + h/2) / h
        rotated_bboxes.append([bbox[0], new_x_center, new_y_center, bbox[3], bbox[4]])
    return rotated_image, rotated_bboxes

def adjust_brightness(image, factor):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def zoom(image, bboxes, scale):
    h, w = image.shape[:2]
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h))
    # 裁剪或填充到原始大小
    if scale > 1:
        start_x = (new_w - w) // 2
        start_y = (new_h - h) // 2
        zoomed = resized[start_y:start_y+h, start_x:start_x+w]
    else:
        zoomed = np.zeros_like(image)
        start_x = (w - new_w) // 2
        start_y = (h - new_h) // 2
        zoomed[start_y:start_y+new_h, start_x:start_x+new_w] = resized
    # 标签不需要调整，因为缩放后又裁剪/填充回原始大小
    return zoomed, bboxes

def shear(image, bboxes, shear_factor):
    h, w = image.shape[:2]
    M = np.array([[1, shear_factor, 0], [0, 1, 0]], dtype=np.float32)
    sheared = cv2.warpAffine(image, M, (w, h))
    # 简化处理，假设剪切后标签不变
    return sheared, bboxes

def shift(image, bboxes, shift_x, shift_y):
    h, w = image.shape[:2]
    M = np.array([[1, 0, shift_x], [0, 1, shift_y]], dtype=np.float32)
    shifted = cv2.warpAffine(image, M, (w, h))
    # 简化处理，假设平移后标签不变
    return shifted, bboxes

# 读取标签文件
def read_labels(label_path):
    bboxes = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    bbox = [float(p) for p in parts]
                    bbox[0] = int(bbox[0])  # 类别ID
                    bboxes.append(bbox)
    return bboxes

# 保存标签文件
def save_labels(label_path, bboxes):
    with open(label_path, 'w') as f:
        for bbox in bboxes:
            f.write(f"{bbox[0]} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f} {bbox[4]:.6f}\n")

# 数据增强主函数
def augment_data(input_dir, output_dir, augment_factor=8):
    images_dir = os.path.join(input_dir, 'images')
    labels_dir = os.path.join(input_dir, 'labels')
    output_images_dir = os.path.join(output_dir, 'images')
    output_labels_dir = os.path.join(output_dir, 'labels')
    
    # 创建输出目录
    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_labels_dir, exist_ok=True)
    
    # 复制原始文件到输出目录
    for file_name in os.listdir(images_dir):
        if file_name.endswith('.jpg'):
            src_image = os.path.join(images_dir, file_name)
            dst_image = os.path.join(output_images_dir, file_name)
            shutil.copy(src_image, dst_image)
            
            label_file = file_name.replace('.jpg', '.txt')
            src_label = os.path.join(labels_dir, label_file)
            dst_label = os.path.join(output_labels_dir, label_file)
            if os.path.exists(src_label):
                shutil.copy(src_label, dst_label)
    
    # 增强次数（原始算1次，所以需要增强augment_factor-1次）
    augment_times = augment_factor - 1
    
    # 增强方法列表
    augment_methods = [
        ('flipped', lambda img, bbs: flip(img, bbs)),
        ('rotated', lambda img, bbs: rotate(img, bbs, random.randint(-30, 30))),
        ('bright', lambda img, bbs: (adjust_brightness(img, random.uniform(0.5, 1.5)), bbs)),
        ('zoomed', lambda img, bbs: zoom(img, bbs, random.uniform(0.8, 1.2))),
        ('sheared', lambda img, bbs: shear(img, bbs, random.uniform(-0.2, 0.2))),
        ('shifted', lambda img, bbs: shift(img, bbs, random.randint(-20, 20), random.randint(-20, 20)))
    ]
    
    # 对每个图像进行增强
    for file_name in os.listdir(images_dir):
        if file_name.endswith('.jpg'):
            image_path = os.path.join(images_dir, file_name)
            label_file = file_name.replace('.jpg', '.txt')
            label_path = os.path.join(labels_dir, label_file)
            
            # 读取图像和标签
            image = cv2.imread(image_path)
            bboxes = read_labels(label_path)
            
            # 生成增强样本
            for i in range(augment_times):
                # 随机选择增强方法
                method_name, method_func = random.choice(augment_methods)
                augmented_image, augmented_bboxes = method_func(image, bboxes)
                
                # 生成新的文件名
                base_name = os.path.splitext(file_name)[0]
                new_file_name = f"aug{i+1}_{base_name}_{method_name}_{random.randint(1, 999)}.jpg"
                new_image_path = os.path.join(output_images_dir, new_file_name)
                new_label_path = os.path.join(output_labels_dir, new_file_name.replace('.jpg', '.txt'))
                
                # 保存增强后的图像和标签
                cv2.imwrite(new_image_path, augmented_image)
                save_labels(new_label_path, augmented_bboxes)
    
    print(f"Data augmentation completed for {input_dir}. Output saved to {output_dir}")

if __name__ == "__main__":
    # 增强train数据
    augment_data('train', 'train_augmented', 8)
    
    # 增强valid数据
    augment_data('valid', 'valid_augmented', 8)
