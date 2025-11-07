import cv2
from ultralytics import YOLO
import pandas as pd
import yt_dlp
import os
import subprocess

def get_player_poses():
    video_path = 'video.mp4'
    slowed_video_path = 'video_slowed.mp4'
    youtube_url = 'https://youtu.be/0mYPTfT0Thk?si=unqV1rHSVRMDvDNb'

    if not os.path.exists(video_path):
        print(f"Video file not found. Downloading from {youtube_url}...")
        ydl_opts = {
            'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
            'outtmpl': video_path,
            'ffmpeg_location': os.path.abspath('./ffmpeg'),
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([youtube_url])

    if not os.path.exists(slowed_video_path):
        print("Slowing down video...")
        ffmpeg_path = './ffmpeg'
        if not os.path.exists(ffmpeg_path):
            print("Error: ffmpeg executable not found in the current directory.")
            return

        command = [
            ffmpeg_path,
            '-i', video_path,
            '-vf', 'setpts=2.0*PTS',
            slowed_video_path
        ]
        try:
            subprocess.run(command, check=True)
            print("Video slowed down successfully.")
        except subprocess.CalledProcessError as e:
            print(f"Error slowing down video: {e}")
            return

    cap = cv2.VideoCapture(slowed_video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video file {slowed_video_path}")
        return

    model = YOLO('yolov8l-pose.pt')
    all_keypoints = []

    frame_number = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, persist=True)

        if results and results[0].boxes and results[0].boxes.id is not None:
            person_ids = results[0].boxes.id.int().cpu().tolist()
            keypoints_data = results[0].keypoints.data

            for person_id, keypoints in zip(person_ids, keypoints_data):
                for keypoint_id, (x, y, conf) in enumerate(keypoints):
                    if conf > 0.5:
                        all_keypoints.append([frame_number, person_id, keypoint_id, x.item(), y.item()])

        frame_number += 1

    cap.release()

    df = pd.DataFrame(all_keypoints, columns=['frame', 'person_id', 'keypoint_id', 'x', 'y'])
    df.to_csv('player_limb_coordinates.csv', index=False)

    print("Player poses extracted and saved to player_limb_coordinates.csv")

if __name__ == '__main__':
    get_player_poses()
