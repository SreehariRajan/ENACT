import cv2
import os

def dir_to_video(frames_dir, out_path, fps=30, ext=".jpg"):
    frames = sorted([
        os.path.join(frames_dir, f)
        for f in os.listdir(frames_dir)
        if f.endswith(ext)
    ])

    assert len(frames) > 0, "No frames found!"

    first = cv2.imread(frames[0])
    H, W, _ = first.shape

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(out_path, fourcc, fps, (W, H))

    for f in frames:
        img = cv2.imread(f)
        video.write(img)

    video.release()
    print(f"Saved video to {out_path}")


if __name__ == "__main__":
    dir_to_video(
        frames_dir="outputs/step_1/contact_vis/renderings_kinect_3d/recording_20210921_S05_S12_02/master",
        out_path="outputs/step_1/contact_vis/renderings_kinect_3d/recording_20210921_S05_S12_02/master_video.mp4",
        fps=30,
    )
