#!/usr/bin/env python3
"""
Dataset Compression Script
数据集压缩分包脚本

This script compresses dataset images into multiple parts,
each part not exceeding 10MB.
此脚本将数据集图片压缩成多个分包，每个分包不超过10MB。
"""

import os
import zipfile
import shutil
from pathlib import Path


def compress_dataset(source_dir: str, output_dir: str, max_size_mb: int = 10):
    """
    Compress images into multiple zip parts.

    Args:
        source_dir: Source directory containing images
        output_dir: Output directory for zip files
        max_size_mb: Maximum size per zip file in MB
    """
    max_size = max_size_mb * 1024 * 1024  # Convert to bytes

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    images = []
    for f in os.listdir(source_dir):
        if Path(f).suffix.lower() in image_extensions:
            images.append(os.path.join(source_dir, f))

    images.sort()
    print(f"Found {len(images)} images in {source_dir}")

    # Compress into parts
    part_num = 1
    current_size = 0
    current_zip = None
    files_in_part = 0

    for img_path in images:
        img_size = os.path.getsize(img_path)

        # Check if need to start new zip
        if current_zip is None or current_size + img_size > max_size:
            if current_zip is not None:
                current_zip.close()
                print(f"  Part {part_num-1}: {files_in_part} files, {current_size/1024/1024:.2f} MB")
            current_zip = zipfile.ZipFile(
                os.path.join(output_dir, f"part_{part_num:03d}.zip"),
                'w', zipfile.ZIP_DEFLATED
            )
            part_num += 1
            current_size = 0
            files_in_part = 0

        # Add file to current zip
        arcname = os.path.basename(img_path)
        current_zip.write(img_path, arcname)
        current_size += img_size
        files_in_part += 1

    # Close last zip
    if current_zip is not None:
        current_zip.close()
        print(f"  Part {part_num-1}: {files_in_part} files, {current_size/1024/1024:.2f} MB")

    return part_num - 1


def main():
    """Main function to compress all dataset parts."""
    base_dir = Path(__file__).parent.parent
    dataset_dir = base_dir / "dataset"
    output_dir = base_dir / "dataset" / "compressed"

    print("="*60)
    print("Dataset Compression Tool - 数据集压缩工具")
    print("="*60)
    print(f"Max size per part: 10 MB")
    print(f"Output directory: {output_dir}")
    print()

    total_parts = 0

    # Compress train images
    print("[1/3] Compressing train images...")
    train_src = dataset_dir / "train" / "images"
    train_out = output_dir / "train"
    parts = compress_dataset(str(train_src), str(train_out))
    total_parts += parts
    print(f"  Created {parts} parts\n")

    # Compress valid images
    print("[2/3] Compressing valid images...")
    valid_src = dataset_dir / "valid" / "images"
    valid_out = output_dir / "valid"
    parts = compress_dataset(str(valid_src), str(valid_out))
    total_parts += parts
    print(f"  Created {parts} parts\n")

    # Compress test images
    print("[3/3] Compressing test images...")
    test_src = dataset_dir / "test" / "images"
    test_out = output_dir / "test"
    parts = compress_dataset(str(test_src), str(test_out))
    total_parts += parts
    print(f"  Created {parts} parts\n")

    print("="*60)
    print(f"Compression complete! Total {total_parts} zip files created.")
    print("="*60)

    # Print summary
    print("\nSummary:")
    for subset in ['train', 'valid', 'test']:
        subset_dir = output_dir / subset
        if subset_dir.exists():
            zips = list(subset_dir.glob("*.zip"))
            total_size = sum(f.stat().st_size for f in zips)
            print(f"  {subset}: {len(zips)} files, {total_size/1024/1024:.2f} MB")


if __name__ == "__main__":
    main()