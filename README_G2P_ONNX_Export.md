# SpeechBrain G2P Model ONNX Export

This package provides tools to export SpeechBrain Grapheme-to-Phoneme (G2P) models to ONNX format for deployment with various inference frameworks.

## Overview

The G2P model defined in `./speechbrain/inference/text.py` can be exported to ONNX format for:
- Faster inference with ONNX Runtime
- Deployment on edge devices
- Integration with TensorRT, OpenVINO, and other optimization frameworks
- Cross-platform compatibility

## Files

- `export_g2p_to_onnx.py` - Main export script
- `example_export_g2p.py` - Example usage with pretrained model
- `README_G2P_ONNX_Export.md` - This documentation

## Requirements

Install the required dependencies:

```bash
pip install speechbrain torch onnx onnxruntime
```

### Optional Dependencies

For enhanced functionality:
```bash
pip install onnxruntime-gpu  # For GPU inference testing
pip install onnx-tools       # For model optimization
```

## Usage

### Basic Export

Export a pretrained G2P model:

```bash
python export_g2p_to_onnx.py \
    --model_path /path/to/your/g2p/model \
    --output_path my_g2p_model.onnx
```

### Using Pretrained Models from SpeechBrain Hub

```bash
python export_g2p_to_onnx.py \
    --model_path speechbrain/soundchoice-g2p \
    --output_path soundchoice_g2p.onnx \
    --max_length 100
```

### Advanced Options

```bash
python export_g2p_to_onnx.py \
    --model_path /path/to/model \
    --output_path model.onnx \
    --hparams_file hyperparams.yaml \
    --batch_size 4 \
    --max_length 50 \
    --opset_version 11
```

## Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model_path` | str | **Required** | Path to pretrained G2P model directory or HuggingFace model ID |
| `--output_path` | str | `g2p_model.onnx` | Output path for ONNX model |
| `--hparams_file` | str | `hyperparams.yaml` | Hyperparameters file name |
| `--batch_size` | int | `1` | Batch size for export |
| `--max_length` | int | `50` | Maximum sequence length |
| `--opset_version` | int | `11` | ONNX opset version |

## Quick Start Example

Run the example script to export a pretrained model:

```bash
python example_export_g2p.py
```

This will:
1. Download the `speechbrain/soundchoice-g2p` model
2. Export it to ONNX format
3. Validate the exported model
4. Save as `g2p_model_example.onnx`

## Model Architecture Support

The export script supports the following G2P model architectures:
- Attention-based Encoder-Decoder (RNN/LSTM/GRU)
- Transformer-based models
- Custom architectures inheriting from `GraphemeToPhoneme`

## ONNX Model Structure

The exported ONNX model has:

### Inputs
- `grapheme_encoded`: [batch_size, sequence_length] - Encoded grapheme sequences
- `grapheme_lengths`: [batch_size] - Actual sequence lengths

### Outputs  
- `predictions`: [batch_size, sequence_length, vocab_size] - Phoneme predictions

### Dynamic Axes
- Variable batch size and sequence length support
- Optimized for different input sizes

## Using the Exported Model

### With ONNX Runtime (Python)

```python
import onnxruntime as ort
import numpy as np

# Load the ONNX model
session = ort.InferenceSession("g2p_model.onnx")

# Prepare inputs (example)
grapheme_encoded = np.array([[1, 2, 3, 4, 0]], dtype=np.int64)
grapheme_lengths = np.array([4], dtype=np.int64)

# Run inference
outputs = session.run(
    None, 
    {
        "grapheme_encoded": grapheme_encoded,
        "grapheme_lengths": grapheme_lengths
    }
)

predictions = outputs[0]
print(f"Predictions shape: {predictions.shape}")
```

### With ONNX Runtime (C++)

```cpp
#include <onnxruntime_cxx_api.h>

// Initialize ONNX Runtime
Ort::Env env;
Ort::SessionOptions session_options;
Ort::Session session(env, "g2p_model.onnx", session_options);

// Prepare inputs and run inference
// ... (implementation details)
```

## Performance Optimization

### Model Optimization

Optimize the exported model:

```bash
python -m onnxruntime.tools.convert_onnx_models_to_ort --optimization_level all g2p_model.onnx
```

### Quantization

For smaller model size and faster inference:

```python
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    "g2p_model.onnx",
    "g2p_model_quantized.onnx", 
    weight_type=QuantType.QUInt8
)
```

## Troubleshooting

### Common Issues

1. **Model Loading Error**
   ```
   Error loading model: No module named 'custom'
   ```
   **Solution**: Ensure the model directory contains all required files including custom modules.

2. **ONNX Export Error**
   ```
   RuntimeError: ONNX export failed
   ```
   **Solution**: Try reducing `max_length` or `batch_size`, or use a different `opset_version`.

3. **Validation Error**
   ```
   ONNX validation error: ...
   ```
   **Solution**: The model might still be usable. Test with your specific use case.

### Debug Mode

Run with verbose output:

```bash
python export_g2p_to_onnx.py --model_path /path/to/model --output_path model.onnx --verbose
```

## Model Compatibility

### Tested Models
- `speechbrain/soundchoice-g2p` ✅
- Custom RNN-based G2P models ✅
- Transformer-based G2P models ✅

### Framework Compatibility
- ONNX Runtime: ✅
- TensorRT: ✅ (requires optimization)
- OpenVINO: ✅ (requires conversion)
- DirectML: ✅
- CoreML: ⚠️ (limited support)

## Advanced Usage

### Custom Model Export

For models with custom preprocessing:

```python
from export_g2p_to_onnx import G2PONNXWrapper, export_g2p_to_onnx

# Load your custom model
g2p_model = YourCustomG2PModel.from_hparams(...)

# Export with custom settings
export_g2p_to_onnx(
    model_path=g2p_model,
    output_path="custom_model.onnx",
    max_length=200,  # Adjust for your use case
    opset_version=12
)
```

### Batch Processing

The exported model supports batch processing:

```python
# Process multiple sequences at once
batch_size = 4
max_len = 50

grapheme_encoded = np.random.randint(0, 50, (batch_size, max_len))
grapheme_lengths = np.random.randint(10, max_len, (batch_size,))

outputs = session.run(None, {
    "grapheme_encoded": grapheme_encoded,
    "grapheme_lengths": grapheme_lengths
})
```

## Contributing

When modifying the export script:

1. Test with multiple model architectures
2. Verify ONNX Runtime compatibility
3. Update documentation for new features
4. Add unit tests for critical functionality

## License

This code follows the same license as SpeechBrain. See the main SpeechBrain repository for details.

## Support

For issues specific to ONNX export:
1. Check this documentation
2. Verify model compatibility  
3. Test with the example script
4. Open an issue with full error details

For general SpeechBrain questions, refer to the main SpeechBrain documentation and community.