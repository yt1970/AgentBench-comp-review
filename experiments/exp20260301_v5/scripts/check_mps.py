import torch
import time

def check_mps():
    print(f"PyTorch version: {torch.__version__}")
    if torch.backends.mps.is_available():
        print("✅ MPS is available")
        device = torch.device("mps")
        
        # Simple benchmark
        x = torch.randn(2000, 2048).to(device)
        y = torch.randn(2048, 2048).to(device)
        
        start = time.time()
        for _ in range(100):
            z = torch.matmul(x, y)
        torch.mps.synchronize()
        end = time.time()
        print(f"🚀 Matrix multiplication test on MPS: {end - start:.4f} seconds")
    else:
        print("❌ MPS is NOT available")

if __name__ == "__main__":
    check_mps()
