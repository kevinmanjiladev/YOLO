import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.predict("image.png", show=False)  # turn off YOLO window

# Get the plotted image
img = results[0].plot()

# Show manually
cv2.imshow("YOLO Result", img)

# Wait until we press 'q'
cv2.waitKey(0)

cv2.destroyAllWindows()
