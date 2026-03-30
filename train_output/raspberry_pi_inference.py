#!/usr/bin/env python3
"""
Lychee Leaf Disease Detection on Raspberry Pi 4B
荔枝叶片病害检测 - 树莓派4B推理脚本

This script runs YOLOv8 model inference on Raspberry Pi 4B using ONNX format.
此脚本使用ONNX格式在树莓派4B上运行YOLOv8模型推理。

Requirements on Raspberry Pi:
树莓派环境依赖:
- Python 3.9+
- onnxruntime: pip install onnxruntime
- opencv-python: pip install opencv-python
- numpy: pip install numpy

Performance tips:
性能建议:
- Use 320x320 image size for faster inference (使用320x320图像尺寸可获得更快推理)
- Enable visual output only when needed (仅在需要时启用可视化输出)
- Use USB 3.0 port for camera if available (如有USB 3.0端口，用于连接摄像头)
"""

import cv2
import numpy as np
import onnxruntime as ort
import time
from pathlib import Path


class LycheeDetector:
    """YOLOv8 ONNX inference class for Raspberry Pi 4B."""

    # Class names for lychee leaf diseases
    CLASS_NAMES = {
        0: 'Curl_Leaf',        # 卷叶病
        1: 'Deficiency_Leaf',  # 缺素症叶片
        2: 'Felt_Leaf',        # 毛毡病
        3: 'Fungal_Leaf_Spot', # 真菌叶斑病
        4: 'Healthy_Leaf',     # 健康叶片
        5: 'Leaf_Blight',      # 叶枯病
        6: 'Leaf_Gall'         # 叶瘿病
    }

    # Chinese names
    CLASS_NAMES_CN = {
        0: '卷叶病',
        1: '缺素症叶片',
        2: '毛毡病',
        3: '真菌叶斑病',
        4: '健康叶片',
        5: '叶枯病',
        6: '叶瘿病'
    }

    def __init__(self, model_path: str, img_size: int = 640, conf_threshold: float = 0.5):
        """
        Initialize the detector.

        Args:
            model_path: Path to ONNX model file
            img_size: Input image size (320 for faster inference on Pi)
            conf_threshold: Confidence threshold for detections
        """
        self.img_size = img_size
        self.conf_threshold = conf_threshold

        # Initialize ONNX runtime session
        # Use CPU execution provider for Raspberry Pi
        self.session = ort.InferenceSession(
            model_path,
            providers=['CPUExecutionProvider']
        )

        # Get model input/output info
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        print(f"Model loaded: {model_path}")
        print(f"Input size: {img_size}x{img_size}")
        print(f"Execution provider: CPU")

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for model inference.

        Args:
            image: Input image (BGR format from OpenCV)

        Returns:
            Preprocessed image tensor
        """
        # Resize image
        img = cv2.resize(image, (self.img_size, self.img_size))

        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Normalize to 0-1 and convert to float32
        img = img.astype(np.float32) / 255.0

        # Transpose to CHW format (channels, height, width)
        img = img.transpose(2, 0, 1)

        # Add batch dimension
        img = np.expand_dims(img, axis=0)

        return img

    def postprocess(self, outputs: np.ndarray, original_shape: tuple,
                    conf_threshold: float = 0.5, iou_threshold: float = 0.45) -> list:
        """
        Postprocess model outputs to get detection results.

        Args:
            outputs: Raw model outputs
            original_shape: Original image shape (h, w)
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS

        Returns:
            List of detections [x1, y1, x2, y2, confidence, class_id]
        """
        predictions = outputs[0]  # Shape: (1, 11, 8400) for YOLOv8

        # Transpose to (8400, 11)
        predictions = predictions.transpose(1, 0)

        # Extract boxes and class scores
        boxes = predictions[:, :4]  # x, y, w, h
        class_scores = predictions[:, 4:]  # class scores

        # Get class with highest score
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[:, class_ids]

        # Filter by confidence threshold
        mask = confidences > conf_threshold
        boxes = boxes[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        # Convert boxes from center format to corner format
        boxes[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1
        boxes[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1
        boxes[:, 2] = boxes[:, 0] + boxes[:, 2]      # x2
        boxes[:, 3] = boxes[:, 1] + boxes[:, 3]      # y2

        # Scale boxes to original image size
        h, w = original_shape
        boxes[:, 0] *= w / self.img_size
        boxes[:, 1] *= h / self.img_size
        boxes[:, 2] *= w / self.img_size
        boxes[:, 3] *= h / self.img_size

        # Apply Non-Maximum Suppression (NMS)
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            confidences.tolist(),
            conf_threshold,
            iou_threshold
        )

        results = []
        for i in indices.flatten():
            x1, y1, x2, y2 = boxes[i]
            conf = confidences[i]
            cls_id = class_ids[i]
            results.append([x1, y1, x2, y2, conf, cls_id])

        return results

    def detect(self, image: np.ndarray, show_result: bool = True,
               language: str = 'en') -> list:
        """
        Run detection on an image.

        Args:
            image: Input image (BGR format)
            show_result: Whether to draw and show results
            language: Language for class names ('en' or 'cn')

        Returns:
            List of detection results
        """
        original_shape = image.shape[:2]

        # Preprocess
        input_tensor = self.preprocess(image)

        # Inference
        start_time = time.time()
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        inference_time = time.time() - start_time

        # Postprocess
        detections = self.postprocess(outputs, original_shape, self.conf_threshold)

        print(f"Inference time: {inference_time:.3f}s ({1/inference_time:.1f} FPS)")
        print(f"Detections: {len(detections)}")

        # Draw results
        if show_result and len(detections) > 0:
            names = self.CLASS_NAMES if language == 'en' else self.CLASS_NAMES_CN
            for det in detections:
                x1, y1, x2, y2, conf, cls_id = det
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                # Draw bounding box
                color = self._get_color(cls_id)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

                # Draw label
                label = f"{names[cls_id]} {conf:.2f}"
                cv2.putText(image, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Show image
            cv2.imshow('Detection Result', image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return detections

    def _get_color(self, class_id: int) -> tuple:
        """Get color for each class."""
        colors = [
            (255, 0, 0),    # Red - Curl_Leaf
            (0, 255, 0),    # Green - Deficiency_Leaf
            (0, 0, 255),    # Blue - Felt_Leaf
            (255, 255, 0),  # Cyan - Fungal_Leaf_Spot
            (0, 255, 255),  # Yellow - Healthy_Leaf
            (255, 0, 255),  # Magenta - Leaf_Blight
            (128, 0, 128),  # Purple - Leaf_Gall
        ]
        return colors[class_id % len(colors)]

    def detect_from_camera(self, camera_id: int = 0, language: str = 'cn'):
        """
        Run real-time detection from camera.

        Args:
            camera_id: Camera device ID (0 for default camera)
            language: Language for display ('en' or 'cn')
        """
        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print(f"Error: Cannot open camera {camera_id}")
            return

        print("Starting real-time detection...")
        print("Press 'q' to quit, 's' to save screenshot")

        names = self.CLASS_NAMES if language == 'en' else self.CLASS_NAMES_CN

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Run detection
            input_tensor = self.preprocess(frame)
            outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
            detections = self.postprocess(outputs, frame.shape[:2], self.conf_threshold)

            # Draw results
            for det in detections:
                x1, y1, x2, y2, conf, cls_id = det
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                color = self._get_color(cls_id)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                label = f"{names[cls_id]} {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Show FPS
            cv2.putText(frame, f"Detections: {len(detections)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow('Lychee Disease Detection', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"detection_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Screenshot saved: {filename}")

        cap.release()
        cv2.destroyAllWindows()


def main():
    """Main function to run detection."""

    # Model path (copy best.onnx to Raspberry Pi)
    MODEL_PATH = "best.onnx"

    # Image path for single image detection
    IMAGE_PATH = "test_image.jpg"

    # Initialize detector
    # Use img_size=320 for faster inference on Raspberry Pi 4B
    detector = LycheeDetector(
        model_path=MODEL_PATH,
        img_size=320,  # 320 for faster, 640 for more accurate
        conf_threshold=0.5
    )

    # Option 1: Detect from single image
    if Path(IMAGE_PATH).exists():
        image = cv2.imread(IMAGE_PATH)
        results = detector.detect(image, show_result=True, language='cn')

        print("\nDetection Results:")
        for det in results:
            x1, y1, x2, y2, conf, cls_id = det
            print(f"  {detector.CLASS_NAMES_CN[cls_id]}: "
                  f"位置({int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}), "
                  f"置信度: {conf:.2f}")

    # Option 2: Real-time detection from camera
    # detector.detect_from_camera(camera_id=0, language='cn')


if __name__ == "__main__":
    main()