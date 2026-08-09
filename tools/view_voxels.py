import open3d as o3d
import pandas as pd

# Read the dumped CSV
print("Loading CSV...")
df = pd.read_csv('world_dump_voxels.csv')

# Build the point-cloud object
pcd = o3d.geometry.PointCloud()

# Feed in the X, Y, Z coordinates
pcd.points = o3d.utility.Vector3dVector(df[['X', 'Y', 'Z']].values)

# Open the interactive 3D viewer
print(f"Loaded {len(df)} voxels. Rendering...")
o3d.visualization.draw_geometries([pcd])