import numpy as np, os

path = "data/Corn"

for seq in range(30):
    for frame in range(20):
        file = f"{path}/{seq}/{frame}.npy"
        arr = np.load(file)

        if np.sum(arr) == 0:
            print("ZERO frame detected:", file)
