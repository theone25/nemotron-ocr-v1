#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import time
from nemotron_ocr.inference.pipeline import NemotronOCR


def main(image_path, merge_level, no_visualize, model_dir, use_trt):
    print(f"Initializing NemotronOCR with {'TensorRT' if use_trt else 'PyTorch'} backend...")
    start_init = time.perf_counter()
    ocr_pipeline = NemotronOCR(model_dir=model_dir, use_trt=use_trt)
    print(f"Initialization took {time.perf_counter() - start_init:.2f} seconds.")

    print(f"Processing image: {image_path}")
    start_proc = time.perf_counter()
    predictions = ocr_pipeline(image_path, merge_level=merge_level, visualize=not no_visualize)
    print(f"Inference took {time.perf_counter() - start_proc:.2f} seconds.")

    print(f"Found {len(predictions)} text regions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run OCR inference and annotate image.")
    parser.add_argument("image_path", type=str, help="Path to the input image.")
    parser.add_argument(
        "--merge-level",
        type=str,
        choices=["word", "sentence", "paragraph"],
        default="paragraph",
        help="Merge level for OCR output (word, sentence, paragraph).",
    )
    parser.add_argument("--no-visualize", action="store_true", help="Do not save the annotated image.")
    parser.add_argument(
        "--model-dir",
        type=str,
        help="Path to the model checkpoints.",
        default="./checkpoints",
    )
    parser.add_argument(
        "--engine",
        type=str,
        choices=["trt", "pytorch"],
        default="trt",
        help="Inference engine to use (trt, pytorch).",
    )
    args = parser.parse_args()

    main(
        args.image_path,
        merge_level=args.merge_level,
        no_visualize=args.no_visualize,
        model_dir=args.model_dir,
        use_trt=(args.engine == "trt"),
    )
