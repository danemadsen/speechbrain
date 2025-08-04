#!/usr/bin/env python3
"""
Test script for G2P ONNX export functionality.

This script tests the export functionality without requiring actual models
by creating mock objects and testing the core logic.

Usage:
    python test_g2p_export.py
"""

import sys
import torch
import torch.nn as nn
import tempfile
import os
from unittest.mock import Mock, MagicMock
import warnings

# Mock the SpeechBrain imports to test without full installation
try:
    from speechbrain.inference.text import GraphemeToPhoneme
    SPEECHBRAIN_AVAILABLE = True
except ImportError:
    SPEECHBRAIN_AVAILABLE = False
    warnings.warn("SpeechBrain not available. Creating mock classes for testing.")


class MockG2PModel:
    """Mock G2P model for testing"""
    def __init__(self):
        self.mods = Mock()
        self.mods.model = MockNeuralNetwork()
        self.hparams = Mock()
        self.hparams.graphemes_count = 50
        self.hparams.bos_index = 0
        self.hparams.eos_index = 1
        self.hparams.blank_index = 2
        
    def eval(self):
        return self


class MockNeuralNetwork(nn.Module):
    """Mock neural network for testing"""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(50, 43)  # 50 graphemes -> 43 phonemes
        
    def forward(self, inputs):
        if isinstance(inputs, tuple):
            graphemes, lengths = inputs
            batch_size, seq_len = graphemes.shape
            # Return mock predictions
            return torch.randn(batch_size, seq_len, 43)
        else:
            batch_size, seq_len = inputs.shape
            return torch.randn(batch_size, seq_len, 43)


def test_onnx_wrapper():
    """Test the ONNX wrapper functionality"""
    print("Testing ONNX wrapper...")
    
    from export_g2p_to_onnx import G2PONNXWrapper
    
    # Create mock model
    mock_g2p = MockG2PModel()
    
    # Create wrapper
    wrapper = G2PONNXWrapper(mock_g2p)
    
    # Test forward pass
    batch_size, seq_len = 2, 10
    graphemes = torch.randint(0, 50, (batch_size, seq_len))
    lengths = torch.randint(5, seq_len, (batch_size,))
    
    with torch.no_grad():
        output = wrapper(graphemes, lengths)
    
    assert output.shape == (batch_size, seq_len, 43), f"Expected shape (2, 10, 43), got {output.shape}"
    print("✓ ONNX wrapper test passed")


def test_dummy_inputs():
    """Test dummy input preparation"""
    print("Testing dummy input preparation...")
    
    from export_g2p_to_onnx import prepare_dummy_inputs
    
    mock_g2p = MockG2PModel()
    
    dummy_inputs = prepare_dummy_inputs(mock_g2p, batch_size=3, max_length=15)
    
    graphemes, lengths = dummy_inputs
    
    assert graphemes.shape == (3, 15), f"Expected graphemes shape (3, 15), got {graphemes.shape}"
    assert lengths.shape == (3,), f"Expected lengths shape (3,), got {lengths.shape}"
    assert torch.all(lengths == 15), "All lengths should be max_length"
    assert torch.all((graphemes >= 0) & (graphemes < 50)), "Graphemes should be in valid range"
    
    print("✓ Dummy inputs test passed")


def test_onnx_export():
    """Test the ONNX export process"""
    print("Testing ONNX export process...")
    
    try:
        import onnx
    except ImportError:
        print("⚠ ONNX not available, skipping export test")
        return
    
    from export_g2p_to_onnx import G2PONNXWrapper
    
    # Create mock model
    mock_g2p = MockG2PModel()
    wrapper = G2PONNXWrapper(mock_g2p)
    
    # Prepare inputs
    batch_size, seq_len = 1, 20
    graphemes = torch.randint(0, 50, (batch_size, seq_len))
    lengths = torch.full((batch_size,), seq_len)
    dummy_inputs = (graphemes, lengths)
    
    # Export to temporary file
    with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as tmp_file:
        temp_path = tmp_file.name
    
    try:
        torch.onnx.export(
            wrapper,
            dummy_inputs,
            temp_path,
            input_names=['grapheme_encoded', 'grapheme_lengths'],
            output_names=['predictions'],
            dynamic_axes={
                'grapheme_encoded': {0: 'batch_size', 1: 'sequence_length'},
                'grapheme_lengths': {0: 'batch_size'},
                'predictions': {0: 'batch_size', 1: 'sequence_length'}
            },
            opset_version=11,
            do_constant_folding=True,
            export_params=True,
            verbose=False
        )
        
        # Validate exported model
        onnx_model = onnx.load(temp_path)
        onnx.checker.check_model(onnx_model)
        
        print(f"✓ ONNX export test passed (model size: {os.path.getsize(temp_path)} bytes)")
        
    except Exception as e:
        print(f"✗ ONNX export test failed: {e}")
        raise
    finally:
        # Clean up
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def test_onnx_runtime():
    """Test ONNX Runtime inference"""
    print("Testing ONNX Runtime inference...")
    
    try:
        import onnxruntime as ort
        import onnx
    except ImportError:
        print("⚠ ONNX Runtime not available, skipping runtime test")
        return
    
    from export_g2p_to_onnx import G2PONNXWrapper
    
    # Create and export model
    mock_g2p = MockG2PModel()
    wrapper = G2PONNXWrapper(mock_g2p)
    
    batch_size, seq_len = 2, 15
    graphemes = torch.randint(0, 50, (batch_size, seq_len))
    lengths = torch.full((batch_size,), seq_len)
    dummy_inputs = (graphemes, lengths)
    
    with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as tmp_file:
        temp_path = tmp_file.name
    
    try:
        # Export
        torch.onnx.export(
            wrapper, dummy_inputs, temp_path,
            input_names=['grapheme_encoded', 'grapheme_lengths'],
            output_names=['predictions'],
            opset_version=11
        )
        
        # Test with ONNX Runtime
        session = ort.InferenceSession(temp_path)
        
        test_inputs = {
            'grapheme_encoded': graphemes.numpy(),
            'grapheme_lengths': lengths.numpy()
        }
        
        outputs = session.run(None, test_inputs)
        
        assert len(outputs) == 1, f"Expected 1 output, got {len(outputs)}"
        assert outputs[0].shape == (batch_size, seq_len, 43), f"Unexpected output shape: {outputs[0].shape}"
        
        print("✓ ONNX Runtime test passed")
        
    except Exception as e:
        print(f"✗ ONNX Runtime test failed: {e}")
        raise
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def main():
    """Run all tests"""
    print("G2P ONNX Export Test Suite")
    print("=" * 40)
    
    tests = [
        test_onnx_wrapper,
        test_dummy_inputs,
        test_onnx_export,
        test_onnx_runtime
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ {test.__name__} failed: {e}")
            failed += 1
            import traceback
            traceback.print_exc()
        print()
    
    print("=" * 40)
    print(f"Test Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All tests passed!")
        return 0
    else:
        print("❌ Some tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())