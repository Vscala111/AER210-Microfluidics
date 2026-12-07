import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

data = pd.read_csv(r"C:\Users\vince\Downloads\sharpbend3D.dat",na_values=["NaN", "nan", ""],)

vx = np.full((60, 60, 20), np.nan)
vy = np.full((60, 60, 20), np.nan)
x = np.full((60, 60, 20), np.nan)
y = np.full((60, 60, 20), np.nan)

i = data["indxGrid"].astype(int) - 1
j = data["indyGrid"].astype(int) - 1
k = data["indzGrid"].astype(int) - 1

vx[i, j, k] = data["vxGrid"]
vy[i, j, k] = data["vyGrid"]
x[i, j, k] = data["xGrid"]
y[i, j, k] = data["yGrid"]

z = 10

plt.figure(figsize=(8, 6))

plt.streamplot(x[:, :, z-1].T, y[:, :, z-1].T, vx[:, :, z-1].T, vy[:, :, z-1].T, color=np.sqrt(vx[:, :, z-1].T**2 + vy[:, :, z-1].T**2), cmap="jet", density=1.5, linewidth=1)

plt.colorbar(label="Velocity (um/s)")
plt.xlabel("x (um)")
plt.ylabel("y (um)")
plt.title("Velocity Streamlines")
plt.axis("equal")
plt.show()