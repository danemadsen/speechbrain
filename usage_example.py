#!/usr/bin/env python3
"""
Comprehensive usage example for G2P ONNX export.

This script demonstrates various ways to use the G2P ONNX export functionality,
including working with pretrained models, custom models, and using the exported
ONNX models for inference.

Usage:
    python usage_example.py

Note: Ensure all dependencies are installed before running this script.
"""

import os
import sys
import tempfile

def example_1_basic_export():
    """Example 1: Basic export of a pretrained model"""
    print("\n" + "="*50)
    print("Example 1: Basic G2P Model Export")
    print("="*50)
    
    from export_g2p_to_onnx import export_g2p_to_onnx
    
    # Export a pretrained model from SpeechBrain Hub
    model_path = "speechbrain/soundchoice-g2p"
    output_path = "basic_g2p_model.onnx"
    
    print(f"Exporting model: {model_path}")
    print(f"Output: {output_path}")
    
    try:
        export_g2p_to_onnx(
            model_path=model_path,
            output_path=output_path,
            max_length=50,
            batch_size=1
        )
        print("✅ Basic export completed successfully!")
        
        if os.path.exists(output_path):
            size_mb = os.path.getsize(output_path) / (1024 * 1024)
            print(f"📁 Model size: {size_mb:.2f} MB")
            
    except Exception as e:
        print(f"❌ Export failed: {e}")


def example_2_custom_parameters():
    """Example 2: Export with custom parameters"""
    print("\n" + "="*50)
    print("Example 2: Custom Parameters Export")
    print("="*50)
    
    from export_g2p_to_onnx import export_g2p_to_onnx
    
    # Export with custom parameters for batch processing
    model_path = "speechbrain/soundchoice-g2p"
    output_path = "batch_g2p_model.onnx"
    
    print(f"Exporting with batch support...")
    
    try:
        export_g2p_to_onnx(
            model_path=model_path,
            output_path=output_path,
            batch_size=8,      # Support larger batches
            max_length=100,    # Support longer sequences
            opset_version=12   # Use newer ONNX opset
        )
        print("✅ Custom parameters export completed!")
        
    except Exception as e:
        print(f"❌ Export failed: {e}")


def example_3_onnx_inference():
    """Example 3: Using the exported ONNX model for inference"""
    print("\n" + "="*50)
    print("Example 3: ONNX Model Inference")
    print("="*50)
    
    try:
        import onnxruntime as ort
        import numpy as np
        
        model_path = "basic_g2p_model.onnx"
        
        if not os.path.exists(model_path):
            print(f"❌ Model file not found: {model_path}")
            print("   Run example 1 first to create the model")
            return
        
        print(f"Loading ONNX model: {model_path}")
        
        # Create ONNX Runtime session
        session = ort.InferenceSession(model_path)
        
        # Print model info
        print("📋 Model Information:")
        for input_meta in session.get_inputs():
            print(f"   Input: {input_meta.name} {input_meta.shape} ({input_meta.type})")
        for output_meta in session.get_outputs():
            print(f"   Output: {output_meta.name} {output_meta.shape} ({output_meta.type})")
        
        # Prepare sample inputs (dummy data for demonstration)
        batch_size = 2
        seq_length = 20
        vocab_size = 50
        
        # Random grapheme sequences
        grapheme_encoded = np.random.randint(0, vocab_size, (batch_size, seq_length), dtype=np.int64)
        grapheme_lengths = np.array([15, 18], dtype=np.int64)  # Actual sequence lengths
        
        print(f"\n🔍 Running inference:")
        print(f"   Input shape: {grapheme_encoded.shape}")
        print(f"   Sequence lengths: {grapheme_lengths}")
        
        # Run inference
        inputs = {
            "grapheme_encoded": grapheme_encoded,
            "grapheme_lengths": grapheme_lengths
        }
        
        outputs = session.run(None, inputs)
        predictions = outputs[0]
        
        print(f"   Output shape: {predictions.shape}")
        print(f"   Output type: {predictions.dtype}")
        
        # Show some statistics
        print(f"\n📊 Prediction Statistics:")
        print(f"   Min value: {predictions.min():.4f}")
        print(f"   Max value: {predictions.max():.4f}")
        print(f"   Mean value: {predictions.mean():.4f}")
        
        print("✅ ONNX inference completed successfully!")
        
    except ImportError:
        print("❌ ONNXRuntime not available. Install with: pip install onnxruntime")
    except Exception as e:
        print(f"❌ Inference failed: {e}")


def example_4_text_to_phonemes():
    """Example 4: Complete text-to-phonemes pipeline (requires SpeechBrain)"""
    print("\n" + "="*50)
    print("Example 4: Text-to-Phonemes Pipeline")
    print("="*50)
    
    try:
        from speechbrain.inference.text import GraphemeToPhoneme
        import torch
        
        # Load the original SpeechBrain model
        print("🔄 Loading original SpeechBrain G2P model...")
        g2p_original = GraphemeToPhoneme.from_hparams("speechbrain/soundchoice-g2p")
        
        # Test text
        test_texts = [
            "hello world",
            "the quick brown fox",
            "grapheme to phoneme conversion"
        ]
        
        print("\n📝 Original SpeechBrain Results:")
        original_results = []
        for text in test_texts:
            phonemes = g2p_original.g2p(text)
            original_results.append(phonemes)
            print(f"   '{text}' -> {' '.join(phonemes)}")
        
        # Now test with ONNX model (would require additional preprocessing)
        print("\n🎯 ONNX Model:")
        print("   (For ONNX inference, you would need to:")
        print("   1. Preprocess text to grapheme tokens")
        print("   2. Encode graphemes to integers")
        print("   3. Run ONNX inference")
        print("   4. Decode predictions back to phonemes)")
        
        print("✅ Pipeline comparison completed!")
        
    except ImportError:
        print("❌ SpeechBrain not available. Install with: pip install speechbrain")
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")


def example_5_model_optimization():
    """Example 5: ONNX model optimization"""
    print("\n" + "="*50)
    print("Example 5: Model Optimization")
    print("="*50)
    
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        import onnx
        
        original_model = "basic_g2p_model.onnx"
        optimized_model = "optimized_g2p_model.onnx"
        
        if not os.path.exists(original_model):
            print(f"❌ Original model not found: {original_model}")
            return
        
        print(f"🔧 Optimizing model: {original_model}")
        
        # Dynamic quantization
        quantize_dynamic(
            original_model,
            optimized_model,
            weight_type=QuantType.QUInt8
        )
        
        # Compare sizes
        original_size = os.path.getsize(original_model) / (1024 * 1024)
        optimized_size = os.path.getsize(optimized_model) / (1024 * 1024)
        reduction = (1 - optimized_size / original_size) * 100
        
        print(f"📊 Optimization Results:")
        print(f"   Original size: {original_size:.2f} MB")
        print(f"   Optimized size: {optimized_size:.2f} MB")
        print(f"   Size reduction: {reduction:.1f}%")
        
        print("✅ Model optimization completed!")
        
    except ImportError:
        print("❌ ONNX optimization tools not available")
    except Exception as e:
        print(f"❌ Optimization failed: {e}")


def example_6_batch_processing():
    """Example 6: Efficient batch processing with ONNX"""
    print("\n" + "="*50)
    print("Example 6: Batch Processing")
    print("="*50)
    
    try:
        import onnxruntime as ort
        import numpy as np
        import time
        
        model_path = "batch_g2p_model.onnx"
        
        if not os.path.exists(model_path):
            print(f"❌ Batch model not found: {model_path}")
            print("   Run example 2 first to create the batch model")
            return
        
        session = ort.InferenceSession(model_path)
        
        # Simulate batch processing
        batch_sizes = [1, 4, 8, 16]
        seq_length = 50
        vocab_size = 50
        
        print("⏱️  Batch Processing Performance:")
        print("   Batch Size | Time (ms) | Throughput (seq/sec)")
        print("   " + "-" * 45)
        
        for batch_size in batch_sizes:
            # Prepare batch data
            grapheme_encoded = np.random.randint(0, vocab_size, (batch_size, seq_length), dtype=np.int64)
            grapheme_lengths = np.random.randint(20, seq_length, (batch_size,), dtype=np.int64)
            
            inputs = {
                "grapheme_encoded": grapheme_encoded,
                "grapheme_lengths": grapheme_lengths
            }
            
            # Measure inference time
            start_time = time.time()
            for _ in range(10):  # Average over 10 runs
                outputs = session.run(None, inputs)
            end_time = time.time()
            
            avg_time_ms = (end_time - start_time) * 100  # 10 runs, convert to ms
            throughput = batch_size / (avg_time_ms / 1000)
            
            print(f"   {batch_size:10d} | {avg_time_ms:7.2f} | {throughput:14.1f}")
        
        print("✅ Batch processing analysis completed!")
        
    except ImportError:
        print("❌ ONNXRuntime not available")
    except Exception as e:
        print(f"❌ Batch processing failed: {e}")


def main():
    """Run all examples"""
    print("🚀 G2P ONNX Export - Comprehensive Usage Examples")
    print("="*60)
    print("This script demonstrates various aspects of G2P ONNX export:")
    print("1. Basic model export")
    print("2. Custom parameters")
    print("3. ONNX inference")
    print("4. Text-to-phonemes pipeline")
    print("5. Model optimization")
    print("6. Batch processing")
    print("\nNote: Some examples require specific dependencies to be installed.")
    
    examples = [
        example_1_basic_export,
        example_2_custom_parameters,
        example_3_onnx_inference,
        example_4_text_to_phonemes,
        example_5_model_optimization,
        example_6_batch_processing
    ]
    
    for i, example in enumerate(examples, 1):
        try:
            example()
        except Exception as e:
            print(f"\n❌ Example {i} failed with error: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*60)
    print("🎉 All examples completed!")
    print("\nNext steps:")
    print("- Install required dependencies: pip install -r requirements_g2p_onnx.txt")
    print("- Try the examples individually")
    print("- Adapt the code for your specific use case")
    print("- Deploy ONNX models to your target platform")


if __name__ == "__main__":
    main()