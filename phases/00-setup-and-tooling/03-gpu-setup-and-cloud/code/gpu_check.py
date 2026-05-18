import time
import torch

def benchmark():

    print("\n=== CPU vs GPU Benchmark ===\n")
    size = 4000

    a_cpu = torch.randn(size, size)
    b_cpu = torch.randn(size, size)

    #----------------------------------
    # CPU benchmark
    #----------------------------------

    start = time.time()
    _ = a_cpu @ b_cpu
    cpu_time = time.time() - start
    print(f"CPU matrix multiply ({size}x{size}): {cpu_time:.3f}s")

    #----------------------------------
    # MPS benchmark
    #----------------------------------

    if torch.backends.mps.is_available():

        gpu = torch.device("mps")

        print("\nUsing Apple GPU via MPS")

        # Move tensors to GPU
        a_gpu = a_cpu.to(gpu)
        b_gpu = b_cpu.to(gpu)
    
        _ = a_gpu @ b_gpu

        # MPS operations are asynchronous
        # So synchronize before timing
        torch.mps.synchronize()

        start = time.time()
        _ = a_gpu @ b_gpu

        # Wait for MPS op. to finish
        torch.mps.synchronize()

        gpu_time = time.time() - start
        print(f"MPS matrix multiply ({size}x{size}): {gpu_time:.3f}s")
        print(f"Speedup: {cpu_time / gpu_time:.2f}x")
    
    else:
        print("\nMPS not available")


if __name__ == "__main__":
    benchmark()
