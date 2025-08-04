#!/usr/bin/env python3
"""
Example script demonstrating how to export a G2P model to ONNX format.

This script downloads a pretrained G2P model and exports it to ONNX format
using the export_g2p_to_onnx module.

Usage:
    python example_export_g2p.py

Requirements:
    - All requirements from export_g2p_to_onnx.py
"""

import os
import tempfile
from export_g2p_to_onnx import export_g2p_to_onnx


def main():
    print("G2P Model ONNX Export Example")
    print("=" * 40)
    
    # Example with a pretrained model from SpeechBrain
    model_source = "speechbrain/soundchoice-g2p"
    output_path = "g2p_model_example.onnx"
    
    print(f"Downloading and exporting model: {model_source}")
    print(f"Output will be saved to: {output_path}")
    
    try:
        # Create a temporary directory for the model
        with tempfile.TemporaryDirectory() as temp_dir:
            print(f"Using temporary directory: {temp_dir}")
            
            # Export the model
            export_g2p_to_onnx(
                model_path=model_source,
                output_path=output_path,
                hparams_file="hyperparams.yaml",
                batch_size=1,
                max_length=50,
                opset_version=11
            )
            
        print("\n" + "=" * 40)
        print("Export completed successfully!")
        print(f"ONNX model saved to: {output_path}")
        
        # Check file size
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path) / (1024 * 1024)
            print(f"Model size: {file_size:.2f} MB")
        
        print("\nYou can now use this ONNX model with:")
        print("- ONNX Runtime")
        print("- TensorRT")
        print("- OpenVINO")
        print("- Or any other ONNX-compatible inference framework")
        
    except Exception as e:
        print(f"Error during export: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()