import cv2
import time

print('Starting collect_force_window.py')
print('OpenCV version:', cv2.__version__)

WIN_NAME = 'Data Collection FORCED'

# Force DirectShow backend on Windows
backend = cv2.CAP_DSHOW
cap = cv2.VideoCapture(0, backend)
print('VideoCapture created. isOpened():', cap.isOpened())

if not cap.isOpened():
    print('Failed to open camera with CAP_DSHOW, trying CAP_MSMF...')
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    print('isOpened():', cap.isOpened())

if not cap.isOpened():
    print('Failed to open camera. Exiting.')
    cap.release()
    exit(1)

# Create window and move it to (100,100)
cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
try:
    cv2.moveWindow(WIN_NAME, 100, 100)
    print('Moved window to (100,100)')
except Exception as e:
    print('moveWindow failed:', e)

cv2.resizeWindow(WIN_NAME, 640, 480)
print('Window created and resized. Entering loop...')

start = time.time()
last_print = 0
while True:
    success, frame = cap.read()
    now = time.time()
    if now - last_print >= 1.0:
        print(f'[t={now-start:.1f}s] read_ok={success}, frame_none={frame is None}')
        last_print = now
    if not success:
        print('Frame read failed, sleeping briefly...')
        time.sleep(0.1)
        continue

    cv2.putText(frame, f'Time: {now-start:.1f}s', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # Show the frame
    cv2.imshow(WIN_NAME, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print('User requested quit via q')
        break

    # auto-exit after 25s to avoid runaway
    if now - start > 25:
        print('Timeout reached (25s), exiting loop')
        break

print('Cleaning up...')
cap.release()
cv2.destroyAllWindows()
print('Done.')
