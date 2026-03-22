"""
Convert gabemagee/gunshot_detection Keras model → TFLite
=========================================================
Run this on a machine with full TensorFlow ONCE.
Copy the resulting .tflite file to the Raspberry Pi.

Usage:
  python convert_to_tflite.py --input path/to/model.h5 --output models/gunshot_detection_1d.tflite

Steps:
  1. Clone the repo:
       git clone https://github.com/gabemagee/gunshot_detection
  2. Download model files from Harvard Dataverse:
       https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/2KI6IH
       -> Look for: model_1.h5  (the 1D CNN — lightest model)
  3. Run this script to convert to TFLite INT8 (quantized, ~50-100KB)
  4. Copy the .tflite file to the Pi under: akash_ear_backend/models/
"""

import argparse
import numpy as np
import os

def convert(input_path: str, output_path: str, quantize: bool = True):
    try:
        import tensorflow as tf
    except ImportError:
        print("ERROR: TensorFlow not found. Install with: pip install tensorflow")
        return

    print(f"Loading Keras model from: {input_path}")
    model = tf.keras.models.load_model(input_path)
    model.summary()

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if quantize:
        print("Applying INT8 dynamic range quantization (reduces size ~4x, minimal accuracy loss)...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        # Optional: Full INT8 quantization (requires representative dataset)
        # Uncomment and adjust if needed:
        # SAMPLE_RATE = 22050
        # CLIP_SEC = 2.0
        # def representative_dataset():
        #     for _ in range(100):
        #         sample = np.random.randn(1, int(SAMPLE_RATE * CLIP_SEC)).astype(np.float32)
        #         yield [sample]
        # converter.representative_dataset = representative_dataset
        # converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        # converter.inference_input_type = tf.int8
        # converter.inference_output_type = tf.int8

    print("Converting...")
    tflite_model = converter.convert()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_kb = len(tflite_model) / 1024
    print(f"\n✅ Saved TFLite model to: {output_path}")
    print(f"   Model size: {size_kb:.1f} KB")
    print(f"\nNext steps:")
    print(f"  1. Copy to Raspberry Pi: scp {output_path} pi@<PI_IP>:~/akash_ear_backend/models/")
    print(f"  2. On Pi, set env var: export ACOUSTIC_MODEL_PATH=models/gunshot_detection_1d.tflite")
    print(f"  3. Run: python acoustic_node.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Keras gunshot model to TFLite")
    parser.add_argument("--input", required=True, help="Path to input .h5 / .keras file")
    parser.add_argument("--output", default="models/gunshot_detection_1d.tflite", help="Output .tflite path")
    parser.add_argument("--no-quantize", action="store_true", help="Skip INT8 quantization")
    args = parser.parse_args()

    convert(args.input, args.output, quantize=not args.no_quantize)
