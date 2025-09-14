import cv2, os, argparse
def extract_frames(input_path, output_dir, step=1):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(input_path)
    idx = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            out_path = os.path.join(output_dir, f'frame_{idx:06d}.jpg')
            cv2.imwrite(out_path, frame)
            saved += 1
        idx += 1
    cap.release()
    print(f"Saved {saved} frames to {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='input video path')
    parser.add_argument('--output', required=True, help='output frames directory')
    parser.add_argument('--step', type=int, default=1, help='frame step')
    args = parser.parse_args()
    extract_frames(args.input, args.output, args.step)
