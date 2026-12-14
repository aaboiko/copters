import numpy as np

def get_axis(roll, pitch):
        x = np.sin(pitch) * np.cos(roll)
        y = np.sin(roll)
        z = -np.cos(pitch) * np.cos(roll)

        return np.array([x, y, z])

print(get_axis(0.1, 0))