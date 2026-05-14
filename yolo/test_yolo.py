import argparse

from ultralytics import YOLO

# some notes 
# trained on COCO => 80 classes 
# only shows objects with confidence > some threshold 
# only shows object that survive non-max suppression


parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True, help="Path to image file")
args = parser.parse_args()

model = YOLO("yolo11n.pt") 

results = model(args.image, device=0)

results[0].show()
results[0].save(filename="yolo_result.jpg")

for box in results[0].boxes:
    cls_id = int(box.cls[0])
    conf = float(box.conf[0])
    xyxy = box.xyxy[0].tolist()

    class_name = model.names[cls_id]

    print(f"{class_name}: {conf:.3f}, box={xyxy}")
