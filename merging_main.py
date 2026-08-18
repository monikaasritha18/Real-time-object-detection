import os
import shutil

# === CONFIGURATION ===
SOURCE_DIR = r"C:\Users\user\Desktop\Merge1"
DEST_DIR = os.path.join(SOURCE_DIR, "ReindexedDataset")
START_INDEX = 80
NUM_CLASSES = 36

# === STEP 1: CREATE NEW DIRECTORY STRUCTURE ===
if os.path.exists(DEST_DIR):
    shutil.rmtree(DEST_DIR)
shutil.copytree(SOURCE_DIR, DEST_DIR)

# === STEP 2: RE-INDEX LABEL FILES ===
label_dirs = [
    os.path.join(DEST_DIR, "labels", "train"),
    os.path.join(DEST_DIR, "labels", "val")
]

for label_dir in label_dirs:
    if not os.path.exists(label_dir):
        continue

    for file_name in os.listdir(label_dir):
        if not file_name.endswith(".txt"):
            continue

        file_path = os.path.join(label_dir, file_name)
        with open(file_path, "r") as f:
            lines = f.readlines()

        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            try:
                old_id = int(parts[0])
                if 0 <= old_id < NUM_CLASSES:
                    new_id = START_INDEX + old_id
                    parts[0] = str(new_id)
                    new_lines.append(" ".join(parts) + "\n")
            except ValueError:
                continue

        # Overwrite the file with new IDs
        with open(file_path, "w") as f:
            f.writelines(new_lines)

# === STEP 3: GENERATE NEW data.yaml ===
yaml_path = os.path.join(DEST_DIR, "data.yaml")

names = [f"class_{i}" for i in range(START_INDEX, START_INDEX + NUM_CLASSES)]

with open(yaml_path, "w") as f:
    f.write("train: images/train\n")
    f.write("val: images/val\n\n")
    f.write(f"nc: {NUM_CLASSES}\n")
    f.write("names:\n")
    for i, name in enumerate(names, start=START_INDEX):
        f.write(f"  {i}: {name}\n")

print("✅ Re-indexing completed successfully!")
print(f"All changes saved in: {DEST_DIR}")
