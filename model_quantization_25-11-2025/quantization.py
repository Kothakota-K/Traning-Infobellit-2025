"""
Complete guide to model quantization: FP32 -> FP16 -> FP8
This script loads a Hugging Face model and compares different precision formats
"""

import torch
import time
import os
from transformers import (
    AutoModelForSequenceClassification, 
    AutoTokenizer,
    AutoModelForCausalLM
)
from datasets import load_dataset
import numpy as np
from tqdm import tqdm

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==================== HELPER FUNCTIONS ====================

def get_model_size(model):
    """Calculate model size in MB"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    size_mb = (param_size + buffer_size) / 1024**2
    return size_mb

def measure_latency(model, tokenizer, texts, num_runs=50):
    """Measure average inference latency"""
    model.eval()
    latencies = []
    
    with torch.no_grad():
        # Warmup
        for _ in range(5):
            inputs = tokenizer(texts[0], return_tensors="pt", 
                             padding=True, truncation=True, max_length=128)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            _ = model(**inputs)
        
        # Actual measurement
        for i in range(num_runs):
            text = texts[i % len(texts)]
            inputs = tokenizer(text, return_tensors="pt", 
                             padding=True, truncation=True, max_length=128)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            if device.type == "cuda":
                torch.cuda.synchronize()
            
            start = time.time()
            _ = model(**inputs)
            
            if device.type == "cuda":
                torch.cuda.synchronize()
            
            end = time.time()
            latencies.append((end - start) * 1000)  # Convert to ms
    
    return np.mean(latencies), np.std(latencies)

def evaluate_accuracy(model, tokenizer, eval_dataset, max_samples=500):
    """Evaluate model accuracy on a dataset"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for i, example in enumerate(tqdm(eval_dataset, desc="Evaluating", total=min(max_samples, len(eval_dataset)))):
            if i >= max_samples:
                break
            
            text = example['text'] if 'text' in example else example['sentence']
            label = example['label']
            
            inputs = tokenizer(text, return_tensors="pt", 
                             padding=True, truncation=True, max_length=128)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            outputs = model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=-1)
            
            correct += (predictions.item() == label)
            total += 1
    
    return (correct / total) * 100

# ==================== FP8 QUANTIZATION HELPER ====================

def quantize_to_fp8(model):
    """
    Quantize model to FP8 (simulated as FP8 isn't natively supported in PyTorch yet)
    Using torch.float8_e4m3fn or torch.float8_e5m2 if available (PyTorch 2.1+)
    """
    if hasattr(torch, 'float8_e4m3fn'):
        fp8_dtype = torch.float8_e4m3fn
        print("Using native FP8 E4M3 format")
    else:
        print("FP8 not natively supported, simulating with INT8")
        # Fallback: quantize to INT8 as approximation
        return quantize_to_int8(model)
    
    model_fp8 = model.to(fp8_dtype)
    return model_fp8

def quantize_to_int8(model):
    """Quantize model to INT8 (as FP8 alternative)"""
    model_int8 = torch.quantization.quantize_dynamic(
        model, 
        {torch.nn.Linear}, 
        dtype=torch.qint8
    )
    return model_int8

# ==================== MAIN SCRIPT ====================

def main():
    # Choose a model (using a smaller model for demonstration)
    MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
    print(f"\n{'='*60}")
    print(f"Loading model: {MODEL_NAME}")
    print(f"{'='*60}\n")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    # ==================== FP32 MODEL ====================
    print("1️⃣  Loading FP32 model...")
    model_fp32 = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32
    ).to(device)
    
    size_fp32 = get_model_size(model_fp32)
    print(f"   ✓ FP32 Model size: {size_fp32:.2f} MB")
    
    # ==================== FP16 MODEL ====================
    print("\n2️⃣  Converting to FP16...")
    model_fp16 = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16
    ).to(device)
    
    size_fp16 = get_model_size(model_fp16)
    print(f"   ✓ FP16 Model size: {size_fp16:.2f} MB")
    print(f"   ✓ Size reduction: {((size_fp32 - size_fp16) / size_fp32 * 100):.2f}%")
    
    # ==================== FP8/INT8 MODEL ====================
    print("\n3️⃣  Converting to FP8/INT8...")
    
    # Move model to CPU for quantization
    model_cpu = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32
    )
    
    # Quantize to INT8 (FP8 equivalent for comparison)
    model_int8 = torch.quantization.quantize_dynamic(
        model_cpu,
        {torch.nn.Linear},
        dtype=torch.qint8
    )
    
    size_int8 = get_model_size(model_int8)
    print(f"   ✓ INT8 Model size: {size_int8:.2f} MB")
    print(f"   ✓ Size reduction from FP32: {((size_fp32 - size_int8) / size_fp32 * 100):.2f}%")
    
    # ==================== LATENCY TESTING ====================
    print(f"\n{'='*60}")
    print("LATENCY COMPARISON")
    print(f"{'='*60}\n")
    
    test_texts = [
        "This movie was absolutely fantastic!",
        "I really didn't enjoy this film.",
        "The plot was confusing but the acting was good.",
        "Best movie I've seen this year!",
        "Waste of time and money."
    ]
    
    print("Measuring FP32 latency...")
    latency_fp32, std_fp32 = measure_latency(model_fp32, tokenizer, test_texts, num_runs=50)
    print(f"   FP32: {latency_fp32:.2f} ± {std_fp32:.2f} ms")
    
    print("\nMeasuring FP16 latency...")
    latency_fp16, std_fp16 = measure_latency(model_fp16, tokenizer, test_texts, num_runs=50)
    print(f"   FP16: {latency_fp16:.2f} ± {std_fp16:.2f} ms")
    print(f"   Speedup: {(latency_fp32 / latency_fp16):.2f}x")
    
    # For INT8, need to use CPU or move back
    print("\nMeasuring INT8 latency (CPU)...")
    device_backup = device
    test_texts_sample = test_texts[:5]
    
    latencies_int8 = []
    for _ in range(10):
        for text in test_texts_sample:
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            start = time.time()
            _ = model_int8(**inputs)
            latencies_int8.append((time.time() - start) * 1000)
    
    latency_int8 = np.mean(latencies_int8)
    std_int8 = np.std(latencies_int8)
    print(f"   INT8: {latency_int8:.2f} ± {std_int8:.2f} ms (CPU)")
    
    # ==================== ACCURACY TESTING ====================
    print(f"\n{'='*60}")
    print("ACCURACY COMPARISON")
    print(f"{'='*60}\n")
    
    # Load evaluation dataset
    print("Loading evaluation dataset (SST-2)...")
    dataset = load_dataset("glue", "sst2", split="validation")
    
    print("\nEvaluating FP32 model...")
    acc_fp32 = evaluate_accuracy(model_fp32, tokenizer, dataset, max_samples=200)
    print(f"   FP32 Accuracy: {acc_fp32:.2f}%")
    
    print("\nEvaluating FP16 model...")
    acc_fp16 = evaluate_accuracy(model_fp16, tokenizer, dataset, max_samples=200)
    print(f"   FP16 Accuracy: {acc_fp16:.2f}%")
    print(f"   Accuracy drop: {(acc_fp32 - acc_fp16):.2f}%")
    
    print("\nEvaluating INT8 model...")
    # Evaluate INT8 on CPU
    acc_int8 = evaluate_accuracy(model_int8, tokenizer, dataset, max_samples=200)
    print(f"   INT8 Accuracy: {acc_int8:.2f}%")
    print(f"   Accuracy drop: {(acc_fp32 - acc_int8):.2f}%")
    
    # ==================== SUMMARY ====================
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}\n")
    
    results = {
        "Precision": ["FP32", "FP16", "INT8"],
        "Size (MB)": [f"{size_fp32:.2f}", f"{size_fp16:.2f}", f"{size_int8:.2f}"],
        "Latency (ms)": [f"{latency_fp32:.2f}", f"{latency_fp16:.2f}", f"{latency_int8:.2f}"],
        "Accuracy (%)": [f"{acc_fp32:.2f}", f"{acc_fp16:.2f}", f"{acc_int8:.2f}"]
    }
    
    # Print as table
    print(f"{'Precision':<12} {'Size (MB)':<12} {'Latency (ms)':<15} {'Accuracy (%)':<12}")
    print("-" * 60)
    for i in range(3):
        print(f"{results['Precision'][i]:<12} {results['Size (MB)'][i]:<12} {results['Latency (ms)'][i]:<15} {results['Accuracy (%)'][i]:<12}")
    
    print(f"\n{'='*60}\n")

if __name__ == "__main__":
    main()
