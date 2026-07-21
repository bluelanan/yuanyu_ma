import cv2
import numpy as np
import time
from multiprocessing import Pool
import multiprocessing as mp

def encode_img(_):
    # 模拟你的相机图像大小 (480x640 RGB)
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    cv2.imencode(".jpg", img)
    return 1

def test_config(processes, threads):
    print(f"\n=== 测试 processes={processes}, threads={threads} ===")

    start = time.time()
    total_tasks = processes * threads * 20  # 每个线程做 20 次编码任务

    try:
        with Pool(processes=processes) as pool:
            results = pool.map(encode_img, range(total_tasks), chunksize=10)
    except Exception as e:
        print(" 崩溃 / 死锁:", e)
        return float("inf")

    end = time.time()
    elapsed = end - start

    print(f"完成 {total_tasks} 次编码，耗时 {elapsed:.2f}s")
    return elapsed

def main():
    test_list = [
        (1, 1),
        (1, 2),
        (2, 2),
        (2, 4),
        (4, 2),
        (4, 4),
        (6, 4),
        (8, 4),
        (10, 5),
        (12, 5),
    ]

    results = {}
    for p, t in test_list:
        time_used = test_config(p, t)
        results[(p, t)] = time_used

    print("\n=== 排序结果（越小越好）===")
    for key, val in sorted(results.items(), key=lambda x: x[1]):
        print(f"{key}: {val:.2f}s")

if __name__ == "__main__":
    mp.set_start_method("fork")  # LeRobot 默认是 fork
    main()

# === 测试 processes=1, threads=1 === 
# 完成 20 次编码，耗时 0.12s 

# === 测试 processes=1, threads=2 === 
# 完成 40 次编码，耗时 0.19s 

# === 测试 processes=2, threads=2 === 
# 完成 80 次编码，耗时 0.20s 

# === 测试 processes=2, threads=4 === 
# 完成 160 次编码，耗时 0.39s 

# === 测试 processes=4, threads=2 === 
# 完成 160 次编码，耗时 0.20s 

# === 测试 processes=4, threads=4 === 
# 完成 320 次编码，耗时 0.39s 

# === 测试 processes=6, threads=4 === 
# 完成 480 次编码，耗时 0.39s 

# === 测试 processes=8, threads=4 === 
# 完成 640 次编码，耗时 0.44s 

# === 测试 processes=10, threads=5 === 
# 完成 1000 次编码，耗时 0.51s 

# === 测试 processes=12, threads=5 === 
# 完成 1200 次编码，耗时 0.50s 

# === 排序结果（越小越好）=== 
# (1, 1): 0.12s 
# (1, 2): 0.19s 
# (2, 2): 0.20s 
# (4, 2): 0.20s 
# (2, 4): 0.39s 
# (4, 4): 0.39s 
# (6, 4): 0.39s 
# (8, 4): 0.44s 
# (12, 5): 0.50s 
# (10, 5): 0.51s
