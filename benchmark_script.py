import torch
import torchvision.models as models
import clip
import time
import numpy as np
import pynvml
import csv
import os


# --- CONFIGURATION ---
BATCH_SIZES_TO_TEST = [32, 64, 128, 256] 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CSV_FILENAME = "thesis_benchmark_data.csv"


# --- HARDWARE MONITORING SETUP ---
try:
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    HAS_NVML = True
except:
    HAS_NVML = False
    print("Warning: pynvml not found/error.")

def get_gpu_stats():
    if not HAS_NVML:
        return {"vram": 0, "util": 0, "pwr": 0}
    try:
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        pwr = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        return {"vram": mem.used / (1024**3), "util": util.gpu, "pwr": pwr}
    except:
        return {"vram": 0, "util": 0, "pwr": 0}

def print_row(model, batch, vram, util, pwr, lat_avg, lat_p99, rps, status, is_header=False):
    fmt = "| {:<22} | {:<6} | {:<9} | {:<7} | {:<8} | {:<11} | {:<11} | {:<11} | {:<8} |"
    
    if is_header:
        content = fmt.format(model, batch, vram, util, pwr, lat_avg, lat_p99, rps, status)
    else:
        model_name = (model[:20] + '..') if len(model) > 22 else model
        
        vram_str = f"{vram:.2f} GB" if isinstance(vram, float) else str(vram)
        util_str = f"{util:.0f} %" if isinstance(util, float) else str(util)
        pwr_str  = f"{pwr:.0f} W" if isinstance(pwr, float) else str(pwr)
        lat_avg_str = f"{lat_avg:.1f} ms" if isinstance(lat_avg, float) else str(lat_avg)
        lat_p99_str = f"{lat_p99:.1f} ms" if isinstance(lat_p99, float) else str(lat_p99)
        rps_str = f"{rps:.1f}" if isinstance(rps, float) else str(rps)

        content = fmt.format(
            model_name, str(batch), vram_str, util_str, pwr_str, 
            lat_avg_str, lat_p99_str, rps_str, status
        )
    
    if is_header:
        print("+" + "-" * (len(content) - 2) + "+")
        print(content)
        print("+" + "-" * (len(content) - 2) + "+")
    else:
        print(content)


# --- BENCHMARK CORE ---
def benchmark_iteration(model, inputs, batch_size):
    try:
        # Warmup
        with torch.no_grad():
            for _ in range(3):
                if isinstance(inputs, list): _ = model(*inputs)
                else: _ = model(inputs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        
        # Measure
        iterations = 20
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        timings = []
        gpu_utils = []
        power_draws = []
        
        with torch.no_grad():
            for _ in range(iterations):
                starter.record()
                if isinstance(inputs, list): _ = model(*inputs)
                else: _ = model(inputs)
                ender.record()
                torch.cuda.synchronize()
                timings.append(starter.elapsed_time(ender))
                
                stats = get_gpu_stats()
                gpu_utils.append(stats['util'])
                power_draws.append(stats['pwr'])
        
        # Aggregation
        avg_ms = np.mean(timings)
        p99_ms = np.percentile(timings, 99)
        fps = (1000 / avg_ms) * batch_size
        avg_util = np.mean(gpu_utils)
        avg_power = np.mean(power_draws)
        max_vram = torch.cuda.max_memory_allocated() / (1024**3)
        
        return True, max_vram, avg_util, avg_power, avg_ms, p99_ms, fps
        
    except RuntimeError as e:
        if "out of memory" in str(e):
            return False, 0, 0, 0, 0, 0, 0
        else:
            raise e


# --- EXECUTION ---
# Init CSV
with open(CSV_FILENAME, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["Model", "Batch", "VRAM_GB", "Util_Pct", "Power_W", "Latency_Avg_ms", "Latency_p99_ms", "Throughput_RPS", "Status"])

print(f"\nSYSTEM BENCHMARK | GPU: {torch.cuda.get_device_name(0)}")
print_row("MODEL", "BATCH", "VRAM", "UTIL%", "PWR(W)", "LAT(Avg)", "LAT(p99)", "RPS", "STATUS", is_header=True)

# Model Definitions
def get_spoof(): return models.resnet18(weights=None)
def in_spoof(b): return torch.randn(b, 3, 224, 224, device=DEVICE)

def get_face(): return models.resnet101(weights=None)
def in_face(b): return torch.randn(b, 3, 112, 112, device=DEVICE)

def get_clip(): 
    m, _ = clip.load("ViT-L/14", device=DEVICE)
    return m
def in_clip(b):
    img = torch.randn(b, 3, 224, 224, device=DEVICE)
    txt = clip.tokenize(["neutral"] * b).to(DEVICE)
    return [img, txt]

test_cases = [
    ("Anti-Spoof (ResNet18)", get_spoof, in_spoof),
    ("Face Recog (AdaFace)", get_face, in_face),
    ("Sentiment (CLIP-L)", get_clip, in_clip)
]

for name, model_loader, input_loader in test_cases:
    try:
        torch.cuda.empty_cache()
        model = model_loader().to(DEVICE)
        model.eval()
    except Exception as e:
        print(f"Error Loading {name}: {e}")
        continue

    for b_size in BATCH_SIZES_TO_TEST:
        try:
            inputs = input_loader(b_size)
            success, vram, util, pwr, lat, p99, fps = benchmark_iteration(model, inputs, b_size)
            
            if success:
                print_row(name, b_size, vram, util, pwr, lat, p99, fps, "OK")
                with open(CSV_FILENAME, 'a', newline='') as f:
                    csv.writer(f).writerow([name, b_size, f"{vram:.4f}", f"{util:.2f}", f"{pwr:.2f}", f"{lat:.2f}", f"{p99:.2f}", f"{fps:.2f}", "OK"])
            else:
                print_row(name, b_size, "-", "-", "-", "-", "-", "-", "OOM")
                with open(CSV_FILENAME, 'a', newline='') as f:
                    csv.writer(f).writerow([name, b_size, "OOM", "", "", "", "", "", "FAIL"])
                break 
            
            del inputs
        except Exception as e:
             print(f"| {name:<22} | {b_size:<6} | ERROR: {str(e)[:40]}")
             break
    
    del model
    torch.cuda.empty_cache()
    print("+" + "-"*119 + "+")

if HAS_NVML: pynvml.nvmlShutdown()
