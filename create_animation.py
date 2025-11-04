import subprocess
import os

def create_animation():
    if not os.path.exists('frames'):
        print("Error: 'frames' directory not found. Please run animate_poses.py first.")
        return

    ffmpeg_path = './ffmpeg'
    if not os.path.exists(ffmpeg_path):
        print("Error: ffmpeg executable not found in the current directory.")
        return

    command = [
        ffmpeg_path,
        '-r', '30',
        '-i', 'frames/frame_%04d.png',
        '-c:v', 'libx264',
        '-vf', 'fps=30',
        '-pix_fmt', 'yuv420p',
        '-y',
        'player_movement_animation.mp4'
    ]

    try:
        subprocess.run(command, check=True)
        print("Animation saved to player_movement_animation.mp4")
    except subprocess.CalledProcessError as e:
        print(f"Error creating animation: {e}")

if __name__ == '__main__':
    create_animation()
