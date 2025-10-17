import os
import cv2
import numpy as np
from tqdm import tqdm

# ---------- CONFIG ----------
DATA_DIR = "data"
OUTPUT_DIR = "data/processed"
FRAME_SIZE = (224, 224)
FRAMES_PER_CLIP = 16
# ----------------------------

def extract_frames(video_path, num_frames=FRAMES_PER_CLIP):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idxs = np.linspace(0, total_frames - 1, num_frames).astype(int)

    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        if i in frame_idxs:
            frame = cv2.resize(frame, FRAME_SIZE)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = frame / 255.0
            frames.append(frame)
    cap.release()
    return np.array(frames, dtype=np.float32)

def process_split(split):
    input_path = os.path.join(DATA_DIR, split)
    output_path = os.path.join(OUTPUT_DIR, split)
    os.makedirs(output_path, exist_ok=True)

    for label in ["fight", "non-fight"]:
        input_folder = os.path.join(input_path, label)
        output_folder = os.path.join(output_path, label)
        os.makedirs(output_folder, exist_ok=True)

        for video_name in tqdm(os.listdir(input_folder), desc=f"{split}/{label}"):
            video_path = os.path.join(input_folder, video_name)
            try:
                frames = extract_frames(video_path)
                if frames.shape[0] == FRAMES_PER_CLIP:
                    np.save(os.path.join(output_folder, video_name.replace(".avi", ".npy").replace(".mp4", ".npy")), frames)
            except Exception as e:
                print(f"Error processing {video_name}: {e}")

if __name__ == "__main__":
    for split in ["train", "test"]:
        process_split(split)
    print("Preprocessing complete.")
