import cv2
from ultralytics import YOLO


# Load the model
model=YOLO("yolov8n.pt")


# open the webcam(0=default camera)
video=cv2.VideoCapture(0)


# set optional width and height
video.set(3,640)
video.set(4,480)


while True:
    success,image=video.read()
    if not success and image is None:
        break

    # Perform detection on the image
    results=model(image)

    # Plot the ressults on the image
    annotated_image=results[0].plot()

    # show th output
    cv2.imshow("YOLO REAL TIME DETECTION",annotated_image)

    # press 'q' to exit
    if cv2.waitKey(1)&0XFF==ord('q'):
        break
    
video.release()
cv2.destroyAllWindows()

