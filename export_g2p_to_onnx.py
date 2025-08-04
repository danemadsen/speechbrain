#!/usr/bin/env python3
"""
Script to export SpeechBrain GraphemeToPhoneme (G2P) model to ONNX format.

This script loads a pretrained G2P model and exports it to ONNX format,
making it compatible with ONNX Runtime and other inference frameworks.

Usage:
    python export_g2p_to_onnx.py --model_path /path/to/model --output_path model.onnx

Requirements:
    - speechbrain
    - torch
    - onnx
    - onnxruntime (optional, for validation)

Authors:
    * Generated for SpeechBrain G2P ONNX export
"""

import argparse
import os
import sys
import traceback
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import onnx
import numpy as np

try:
    import onnxruntime as ort
    ONNXRUNTIME_AVAILABLE = True
except ImportError:
    ONNXRUNTIME_AVAILABLE = False
    warnings.warn("ONNXRuntime not available. Validation will be skipped.")

from speechbrain.inference.text import GraphemeToPhoneme


class G2PONNXWrapper(nn.Module):
    """
    Wrapper class to prepare G2P model for ONNX export.
    
    This wrapper extracts the core neural network components from the
    GraphemeToPhoneme inference class and presents them in a format
    suitable for ONNX export.
    """
    
    def __init__(self, g2p_model):
        super(G2PONNXWrapper, self).__init__()
        self.g2p_model = g2p_model
        
        # Extract the core model components
        self.model = g2p_model.mods.model
        
        # Store encoders for input preprocessing
        self.grapheme_encoder = getattr(g2p_model.hparams, 'grapheme_encoder', None)
        self.phoneme_encoder = getattr(g2p_model.hparams, 'phoneme_encoder', None)
        
        # Store important parameters
        self.bos_index = getattr(g2p_model.hparams, 'bos_index', 0)
        self.eos_index = getattr(g2p_model.hparams, 'eos_index', 1)
        self.blank_index = getattr(g2p_model.hparams, 'blank_index', 2)
        
    def forward(self, grapheme_encoded, grapheme_lengths):
        """
        Forward pass for ONNX export.
        
        Arguments
        ---------
        grapheme_encoded : torch.Tensor
            Encoded grapheme sequences [batch, max_length]
        grapheme_lengths : torch.Tensor  
            Actual lengths of each sequence [batch]
            
        Returns
        -------
        predictions : torch.Tensor
            Model predictions [batch, max_length, vocab_size]
        """
        # Prepare input for the model
        grapheme_encoded_with_lengths = (grapheme_encoded, grapheme_lengths)
        
        # Run the model
        if hasattr(self.model, 'forward'):
            # Handle different model architectures
            try:
                predictions = self.model(grapheme_encoded_with_lengths)
            except TypeError:
                # If the model expects different arguments
                predictions = self.model(grapheme_encoded)
        else:
            raise ValueError("Model does not have a forward method")
            
        return predictions


def prepare_dummy_inputs(g2p_model, batch_size=1, max_length=20):
    """
    Prepare dummy inputs for ONNX export.
    
    Arguments
    ---------
    g2p_model : GraphemeToPhoneme
        The loaded G2P model
    batch_size : int
        Batch size for dummy inputs
    max_length : int
        Maximum sequence length for dummy inputs
        
    Returns
    -------
    dummy_inputs : tuple
        Tuple of dummy inputs (grapheme_encoded, grapheme_lengths)
    """
    
    # Get vocabulary size from the model
    if hasattr(g2p_model.hparams, 'graphemes_count'):
        vocab_size = g2p_model.hparams.graphemes_count
    elif hasattr(g2p_model.hparams, 'enc_num_embeddings'):
        vocab_size = g2p_model.hparams.enc_num_embeddings
    else:
        # Default fallback
        vocab_size = 50
        warnings.warn(f"Could not determine vocabulary size, using default: {vocab_size}")
    
    # Create dummy encoded graphemes (random integers within vocab range)
    dummy_graphemes = torch.randint(0, vocab_size, (batch_size, max_length), dtype=torch.long)
    
    # Create dummy lengths (all sequences use full length for simplicity)
    dummy_lengths = torch.full((batch_size,), max_length, dtype=torch.long)
    
    return (dummy_graphemes, dummy_lengths)


def export_g2p_to_onnx(model_path, output_path, hparams_file="hyperparams.yaml", 
                       batch_size=1, max_length=20, opset_version=11):
    """
    Export G2P model to ONNX format.
    
    Arguments
    ---------
    model_path : str
        Path to the pretrained G2P model
    output_path : str
        Path where ONNX model will be saved
    hparams_file : str
        Name of hyperparameters file
    batch_size : int
        Batch size for export
    max_length : int
        Maximum sequence length
    opset_version : int
        ONNX opset version to use
    """
    
    print(f"Loading G2P model from: {model_path}")
    
    try:
        # Load the pretrained G2P model
        g2p_model = GraphemeToPhoneme.from_hparams(
            source=model_path,
            hparams_file=hparams_file,
            run_opts={"device": "cpu"}  # Use CPU for export
        )
        print("Model loaded successfully!")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Set model to evaluation mode
    g2p_model.eval()
    
    # Create ONNX wrapper
    onnx_wrapper = G2PONNXWrapper(g2p_model)
    onnx_wrapper.eval()
    
    # Prepare dummy inputs
    print("Preparing dummy inputs...")
    dummy_inputs = prepare_dummy_inputs(g2p_model, batch_size, max_length)
    
    # Define input names and dynamic axes
    input_names = ['grapheme_encoded', 'grapheme_lengths']
    output_names = ['predictions']
    
    # Dynamic axes for variable sequence lengths
    dynamic_axes = {
        'grapheme_encoded': {0: 'batch_size', 1: 'sequence_length'},
        'grapheme_lengths': {0: 'batch_size'},
        'predictions': {0: 'batch_size', 1: 'sequence_length'}
    }
    
    print(f"Exporting model to ONNX format: {output_path}")
    
    try:
        # Export to ONNX
        torch.onnx.export(
            onnx_wrapper,
            dummy_inputs,
            output_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=True,
            export_params=True,
            verbose=False
        )
        print("ONNX export completed successfully!")
        
    except Exception as e:
        print(f"Error during ONNX export: {e}")
        traceback.print_exc()
        sys.exit(1)
    
    # Validate the exported model
    print("Validating exported ONNX model...")
    try:
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model validation passed!")
        
        # Print model info
        print(f"Model inputs: {[input.name for input in onnx_model.graph.input]}")
        print(f"Model outputs: {[output.name for output in onnx_model.graph.output]}")
        
    except Exception as e:
        print(f"ONNX validation error: {e}")
        warnings.warn("ONNX model validation failed, but export might still be usable")
    
    # Test with ONNX Runtime if available
    if ONNXRUNTIME_AVAILABLE:
        print("Testing with ONNX Runtime...")
        try:
            ort_session = ort.InferenceSession(output_path)
            
            # Prepare test inputs
            test_inputs = {
                'grapheme_encoded': dummy_inputs[0].numpy(),
                'grapheme_lengths': dummy_inputs[1].numpy()
            }
            
            # Run inference
            ort_outputs = ort_session.run(None, test_inputs)
            print(f"ONNX Runtime test successful! Output shape: {ort_outputs[0].shape}")
            
        except Exception as e:
            print(f"ONNX Runtime test failed: {e}")
            warnings.warn("ONNX Runtime test failed, but model might still be usable")
    
    print(f"\nG2P model successfully exported to: {output_path}")
    print(f"Model size: {os.path.getsize(output_path) / (1024*1024):.2f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="Export SpeechBrain G2P model to ONNX format"
    )
    
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the pretrained G2P model directory"
    )
    
    parser.add_argument(
        "--output_path", 
        type=str,
        default="g2p_model.onnx",
        help="Output path for the ONNX model (default: g2p_model.onnx)"
    )
    
    parser.add_argument(
        "--hparams_file",
        type=str,
        default="hyperparams.yaml",
        help="Name of hyperparameters file (default: hyperparams.yaml)"
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for export (default: 1)"
    )
    
    parser.add_argument(
        "--max_length",
        type=int,
        default=50,
        help="Maximum sequence length (default: 50)"
    )
    
    parser.add_argument(
        "--opset_version",
        type=int,
        default=11,
        help="ONNX opset version (default: 11)"
    )
    
    args = parser.parse_args()
    
    # Validate input path
    if not os.path.exists(args.model_path):
        print(f"Error: Model path does not exist: {args.model_path}")
        sys.exit(1)
    
    # Create output directory if needed
    output_dir = os.path.dirname(args.output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Export the model
    export_g2p_to_onnx(
        model_path=args.model_path,
        output_path=args.output_path,
        hparams_file=args.hparams_file,
        batch_size=args.batch_size,
        max_length=args.max_length,
        opset_version=args.opset_version
    )


if __name__ == "__main__":
    main()