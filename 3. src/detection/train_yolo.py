from ultralytics import YOLO

def train_model():
    model = YOLO("yolo11n.pt")

    results = model.train(
        data= "path/to/data.yaml",
        epochs= 50, imsz= 640,
        batch=16, device = 0,
        project = "4. models/detection",
        name= "bird_drone_yolo"
    )
    return results
if __name__=="___main___":
    train_model()