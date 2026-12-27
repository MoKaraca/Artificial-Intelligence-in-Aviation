from ultralytics import YOLO

def main():
    # TODO: Once you have completed your yolo11-p2-exercise.yaml, 
    # point the YOLO initialization to your custom YAML file.
    # We initialize it this way to build the model structure from scratch.
    print("Initializing custom YOLO model...")
    model = YOLO('yolo11-p2-exercise.yaml')

    # Check the model info to see if the P2 layer was successfully added.
    # Look for an increase in layers and a new Detect head output.
    model.info()
    
    # TODO: Provide your dataset yaml here when you're ready to train.
    dataset_yaml = 'coco8.yaml' # Replace with your dataset
    
    print("\nStarting training...")
    # Train the model
    # We use fewer epochs and imgsz=640 for a quick test run.
    results = model.train(
        data=dataset_yaml,
        epochs=10,       
        imgsz=640,
        batch=8,
        device='cpu' # '0' for GPU, or 'cpu'
    )
    
    print("\nTraining completed.")

if __name__ == '__main__':
    main()
