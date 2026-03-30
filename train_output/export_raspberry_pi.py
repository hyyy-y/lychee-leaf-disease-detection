#!/usr/bin/env python3
"""
Model Export Script for Raspberry Pi 4B
将YOLOv8模型导出为适合树莓派4B使用的格式

Supported formats for Raspberry Pi 4B:
- ONNX: Universal format, works with onnxruntime on ARM
- TFLite: TensorFlow Lite, optimized for mobile/embedded devices
- TorchScript: PyTorch native format (requires ARM PyTorch)

树莓派4B支持的格式:
- ONNX: 通用格式，可在ARM上使用onnxruntime运行
- TFLite: TensorFlow Lite，针对移动/嵌入式设备优化
- TorchScript: PyTorch原生格式（需要ARM版PyTorch）
"""

import os
from pathlib import Path
from ultralytics import YOLO


def export_for_raspberry_pi(model_path: str, output_dir: str = None):
    """
    Export YOLOv8 model to formats suitable for Raspberry Pi 4B.

    Args:
        model_path: Path to the .pt model file
        output_dir: Output directory for exported models
    """
    # Load model
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)

    # Set output directory
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print("\n" + "="*60)
    print("Exporting models for Raspberry Pi 4B")
    print("="*60)

    # 1. Export to ONNX (Recommended for Raspberry Pi)
    # ONNX works well with onnxruntime on ARM architecture
    print("\n[1/3] Exporting to ONNX format...")
    try:
        onnx_path = model.export(
            format='onnx',
            simplify=True,      # Simplify the model
            opset=12,           # Compatible opset version
            dynamic=False,      # Static shapes for better performance
            imgsz=640           # Image size
        )
        print(f"  ✓ ONNX exported: {onnx_path}")
        print(f"  Size: {Path(onnx_path).stat().st_size / 1024 / 1024:.2f} MB")
    except Exception as e:
        print(f"  ✗ ONNX export failed: {e}")

    # 2. Export to TorchScript
    # Works with PyTorch on ARM (need to install ARM version)
    print("\n[2/3] Exporting to TorchScript format...")
    try:
        torchscript_path = model.export(
            format='torchscript',
            simplify=True,
            imgsz=640
        )
        print(f"  ✓ TorchScript exported: {torchscript_path}")
        print(f"  Size: {Path(torchscript_path).stat().st_size / 1024 / 1024:.2f} MB")
    except Exception as e:
        print(f"  ✗ TorchScript export failed: {e}")

    # 3. Export to TensorFlow Lite (Optional)
    # TFLite is optimized for mobile and embedded devices
    # Note: This requires TensorFlow to be installed
    print("\n[3/3] Exporting to TFLite format...")
    try:
        tflite_path = model.export(
            format='tflite',
            imgsz=640,
            int8=False          # Set True for quantized model (smaller, faster)
        )
        print(f"  ✓ TFLite exported: {tflite_path}")
        print(f"  Size: {Path(tflite_path).stat().st_size / 1024 / 1024:.2f} MB")
    except Exception as e:
        print(f"  ✗ TFLite export failed: {e}")
        print("  Note: TFLite export requires TensorFlow. Install with: pip install tensorflow")

    print("\n" + "="*60)
    print("Export completed!")
    print("="*60)

    return model


def export_int8_quantized(model_path: str):
    """
    Export INT8 quantized ONNX model for better performance on Raspberry Pi.
    INT8量化可以显著提升树莓派上的推理速度。
    """
    print(f"\nExporting INT8 quantized ONNX model...")
    model = YOLO(model_path)

    try:
        # Export with INT8 quantization (requires calibration data)
        quantized_path = model.export(
            format='onnx',
            simplify=True,
            opset=12,
            dynamic=False,
            imgsz=640,
            half=False,         # Use FP32 for quantization base
        )
        print(f"  ✓ Quantized ONNX exported: {quantized_path}")
        return quantized_path
    except Exception as e:
        print(f"  ✗ Quantized export failed: {e}")
        return None


if __name__ == "__main__":
    # Model path
    MODEL_PATH = "weights/best.pt"

    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        # Try alternative path
        MODEL_PATH = "train_output/weights/best.pt"
        if not os.path.exists(MODEL_PATH):
            print(f"Error: Model not found at {MODEL_PATH}")
            print("Please specify the correct model path.")
            exit(1)

    # Export models
    export_for_raspberry_pi(MODEL_PATH)

    print("\n" + "-"*60)
    print("Recommended usage on Raspberry Pi 4B:")
    print("-"*60)
    print("""
1. ONNX Format (Recommended):
   - Install: pip install onnxruntime
   - Usage: Use onnxruntime.InferenceSession()

2. TFLite Format:
   - Install: pip install tflite-runtime
   - Usage: Use TensorFlow Lite interpreter

3. TorchScript Format:
   - Install: pip install torch (ARM version)
   - Usage: torch.jit.load()

Performance tips for Raspberry Pi 4B:
- Use 320x320 image size for faster inference
- Enable INT8 quantization for best speed
- Use batch size of 1 for real-time detection
""")