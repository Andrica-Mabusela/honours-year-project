import os
import cv2
from pathlib import Path
from moviepy import VideoFileClip

VIDEO_DIR = Path("../Dataset/videos")
AUDIO_DIR = Path("../Dataset/audios")
FRAMES_OUTPUT_DIR = Path("../Dataset/frames")
EVERY_N_FRAMES = 1
FRAME_FILE_FORMAT = "jpg"
QUALITY = 95

# We Extract One Frame every N frames
def extract_n_frames(video_path):
    captured_video = cv2.VideoCapture(video_path)
    if not captured_video.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    file_stem = Path(video_path).stem
    total_frames = int(captured_video.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_per_second = captured_video.get(cv2.CAP_PROP_FPS)
    width = int(captured_video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(captured_video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"video Information: {total_frames} frames | {frames_per_second:.2f} fps | {width} x {height}")
    print(f"Extracting every {EVERY_N_FRAMES} frames -> ~ {total_frames // EVERY_N_FRAMES} images \n")
    
    os.makedirs(f"{FRAMES_OUTPUT_DIR}/{file_stem}", exist_ok=True)
    saved = 0
    frame_index = 0
    
    while True:
        ret, frame = captured_video.read()
        if not ret:
            break
        
        if frame_index % EVERY_N_FRAMES == 0:
            timestamp = frame_index / frames_per_second
            filename = f"frame_{frame_index:06d}_{timestamp:.2f}s.{FRAME_FILE_FORMAT}"
            filepath = os.path.join(f"{FRAMES_OUTPUT_DIR}/{file_stem}", filename)
            
            if FRAME_FILE_FORMAT.lower() == "jpg":
                cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
            elif FRAME_FILE_FORMAT.lower() == "png":
                cv2.imwrite(filepath, frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            else:
                cv2.imwrite(filepath, frame)

            saved += 1
            print(f"Saved: {filename}")
        
        frame_index += 1
    
    captured_video.release()
    print(f"\Done! {saved} frames saved to {FRAMES_OUTPUT_DIR}/{file_stem}/")
    return saved



def extract_audio(video_path):
    AUDIO_DIR.mkdir(exist_ok=True)

    for video_path in VIDEO_DIR.glob("*.mp4"):

        video = VideoFileClip(str(video_path))

        if video.audio is None:
            print("\033[91mNo Audio track found\033[0m")
            video.close()
            continue
        
        output_audio = AUDIO_DIR / f"{video_path.stem}.wav"
        
        video.audio.write_audiofile(
            str(output_audio),
            codec="pcm_s16le"
        )

        video.close()


def main():
    for video_path in VIDEO_DIR.iterdir():
        extract_n_frames(video_path)
        extract_audio(video_path)


if __name__ == "__main__":
    main()
    
    
    