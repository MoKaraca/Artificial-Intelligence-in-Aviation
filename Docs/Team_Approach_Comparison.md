# Comparative Analysis of Team Approaches

## A. Executive Overview
This document provides a comparative analysis of three teams (Spatium Vision, Eflatun AI, and Minik Şef) participating in the Artificial Intelligence in Transportation Competition. While all three teams focus on object detection in aerial/drone imagery to fulfill competition requirements, their technical approaches diverge significantly. Spatium Vision pursues a dual approach combining bounding box detection (YOLOR/YOLOX) with advanced instance segmentation (SparseInst, maYOLACT) and synthetic data. Eflatun AI relies on a purely bounding box approach utilizing YOLOv5 but introduces a custom frame slicing technique to process high-resolution images effectively. Minik Şef also utilizes YOLOv5 for bounding box detection but focuses heavily on temporal tracking stability, employing both AI-based tracking (StrongSort) and deterministic tracking (OpenCV KCF) to improve detection persistence.

## B. Team-by-Team Analysis

### Spatium Vision
* **Overall approach and strategy:** The team aims for high-accuracy object detection and landing control using an End-to-End (E2E) structure. They tackle both bounding box detection and instance segmentation, utilizing an ensemble method.
* **System architecture:** An ensemble structure comprising YOLOR and YOLOX for bounding box detection, alongside SparseInst and maYOLACT for instance segmentation. They also integrate ORB, AKAZE, and BRISK for landing control.
* **Methodology:** They rely on deep learning object detection paired with data augmentation and synthetic data integration to handle the dataset.
* **Algorithms and models:** YOLOR, YOLOX, DAB-Transformers, SparseInst, maYOLACT. Traditional computer vision algorithms (ORB, AKAZE, BRISK).
* **Technologies, frameworks, and tools:** CVAT and LabelImg for labeling, Albumentations, AutoAugment.
* **Implementation details:** The models work simultaneously to ensure good detection and landing capabilities. 
* **Key design decisions:** Using synthetic images from the video game GTA V to generate segment-labeled data, addressing data scarcity. 
* **Testing and validation:** Tested over 200 epochs (YOLOR) and 300 epochs (YOLOX), obtaining specific Precision, Recall, and mAP metrics.
* **Performance evaluation:** YOLOR achieved 0.9555 mAP@.5, and YOLOX achieved 0.9234 mAP@.5. 
* **Optimizations:** Data augmentation (AutoAugment, Albumentations).
* **Unique techniques:** Using GTA V for synthetic data generation. Using Mask-aware IoU.
* **Strengths:** Highly comprehensive model architecture utilizing both bounding boxes and instance segmentation. Strong evaluation metrics.
* **Weaknesses/Limitations:** As stated in their report, despite good UAP/UAI landing area detection, their landing control was initially not at the desired level, necessitating the addition of ORB/AKAZE/BRISK.
* **Trade-offs:** The report mentions exploring UNet++ but dropping it due to slowness, opting for SparseInst and maYOLACT for real-time capability.

### Eflatun AI
* **Overall approach and strategy:** The team focuses on enhancing bounding box detection for small objects (especially humans) by slicing high-resolution images into smaller crops before feeding them into the model.
* **System architecture:** A pipeline consisting of a custom "Frame Slicer", a YOLOv5 detection model, and a Non-Maximum Suppression (NMS) algorithm to merge outputs.
* **Methodology:** Slicing images into multiple squares (typically 4, up to 10), performing color manipulation, detecting objects, and mapping coordinates back to the original plane.
* **Algorithms and models:** YOLOv5 (chosen after comparing 5 different models). Custom Numpy-based NMS.
* **Technologies, frameworks, and tools:** Python, Numpy, OneDrive (for 300GB collaborative sync).
* **Implementation details:** The team wrapped their cropping algorithm in a custom Python Class containing Metadata to easily store different information and apply normalization equations.
* **Key design decisions:** Relying entirely on image slicing rather than attempting to train a model on very large single images. Using an AI-assisted labeling workflow.
* **Testing and validation:** Testing showed a 40% increase in success for detecting small objects (humans) when using the multiple-input (slicing) method.
* **Performance evaluation:** The system runs at approximately 2 FPS, with YOLOv5 taking 0.027 seconds per detection.
* **Optimizations:** Iterative frame detection, bringing 16:9 aspect ratios to 1:1. 
* **Unique techniques:** Frame Slicer algorithm. AI pre-labeling with manual correction. Collaborative OneDrive cloud pipeline.
* **Strengths:** Excellent handling of small objects in large frames. Fast execution (0.027s per detection).
* **Weaknesses/Limitations:** High computational complexity in recomposing and filtering overlapping sliced frames.
* **Trade-offs:** Trading memory and processing steps (managing metadata for sliced images) for higher accuracy on small objects.

### Minik Şef
* **Overall approach and strategy:** The team prioritizes frame-to-frame detection stability and tracking over single-frame accuracy, utilizing multiple tracking algorithms to compensate for model misses.
* **System architecture:** A sequential pipeline: Video Stream -> Scene Change Detection -> YOLOv5 Object Detection -> StrongSort (osnet_x1) Tracking -> KCF Tracker -> Out of Bounds Control.
* **Methodology:** Using YOLOv5 for primary detection and using a PyTorch-based DeepSort/StrongSort and an OpenCV-based KCF Tracker to maintain object IDs across frames. They also implemented algorithms to reset trackers during scene changes.
* **Algorithms and models:** YOLOv5. StrongSort (DeepSort) with osnet (chosen over 25 models like ResNet). KCF Tracker (deterministic tracking).
* **Technologies, frameworks, and tools:** PyTorch, OpenCV.
* **Implementation details:** Built control logic to remove anomalous tracker behavior (e.g., preventing the number of objects from suddenly increasing drastically due to tracker errors, removing overlapping tracking boxes).
* **Key design decisions:** Curating 1300 stock and drone videos (Envato, Pexels) to explicitly teach the model "Turkey-specific" features (Getir/Yemeksepeti couriers, local trash cans). 
* **Testing and validation:** Tested on sample videos, stock videos, and hand-shot videos. 
* **Performance evaluation:** Around 10% of total detections (6585 out of 62279) were generated by the tracker. 70% estimated success rate at 0.42 confidence. Model runs at 5 FPS (0.2s per frame).
* **Optimizations:** Scene change detection using RGB pixel variance to prevent tracker drift.
* **Unique techniques:** Integrating both AI tracking and deterministic (KCF) tracking simultaneously. RGB variance scene change detector. Massive stock video integration for local features.
* **Strengths:** Highly resilient to temporary occlusions and single-frame model failures. Strong dataset diversity. 
* **Weaknesses/Limitations:** As noted in their report, the team struggled with objective algorithmic evaluation due to a lack of a strict test dataset.
* **Trade-offs:** Accepted a lower FPS (5 FPS) and lower confidence threshold (0.42) to run a complex, multi-stage tracking pipeline.

## C. Side-by-Side Comparison

| Category | Spatium Vision | Eflatun AI | Minik Şef |
| :--- | :--- | :--- | :--- |
| **Architecture** | Ensemble (Detection + Instance Segmentation) | Frame Slicing + Detection + NMS Merge | Detection + Deep Tracking + Deterministic Tracking |
| **Methodology** | Deep learning with synthetic data integration | Image splitting/cropping for small object focus | Continuous tracking to fill detection gaps |
| **Algorithms** | DAB-Transformers, SparseInst, maYOLACT, ORB/AKAZE/BRISK | Frame Slicer, Custom Numpy NMS | RGB Variance Scene Change, StrongSort, KCF Tracker |
| **Models** | YOLOR, YOLOX | YOLOv5 | YOLOv5, osnet_x1 |
| **Technologies** | CVAT, LabelImg, Albumentations, AutoAugment | Python, Numpy, OneDrive | PyTorch, OpenCV |
| **Implementation** | End-to-End multi-model approach | Custom Python Class for Metadata management | Multi-stage cascading pipeline with error-checkers |
| **Testing** | Epoch-based testing (mAP, Precision, Recall) | Comparative testing of single vs. multi-input | Visual estimation, tracking vs. detection ratio count |
| **Evaluation** | YOLOR (0.9555 mAP@.5), YOLOX (0.9234 mAP@.5) | ~2 FPS, 0.027s/detection, 40% human detection boost | ~5 FPS, 0.2s/frame, ~70% success at 0.42 conf |
| **Optimizations** | AutoAugment and Albumentations | Color manipulation during slicing | Overlapping DeepSort removal, Tracker resets |
| **Unique Features**| GTA V synthetic data generation | Frame slicing, AI-assisted labeling | KCF tracking, Turkey-specific stock videos |

## D. What Each Team Did That the Others Did Not

**Spatium Vision — Unique Contributions**
* **Instance Segmentation:** They are the only team to implement instance segmentation (SparseInst, maYOLACT) alongside bounding boxes. The reports do not mention segmentation for the other teams.
* **Synthetic Data via Video Games:** They generated synthetic training data by integrating a drone system into Grand Theft Auto V (GTA V).
* **Keypoint/Feature Extractors:** They uniquely utilized traditional feature-matching algorithms (ORB, AKAZE, BRISK) specifically for landing control. 
* **DAB-Transformers:** They investigated transformer-based models (DAB-DETR).

**Eflatun AI — Unique Contributions**
* **Frame Slicing Algorithm:** They uniquely implemented a method to slice a single frame into multiple pieces (up to 10) to feed into the model, boosting small object detection.
* **AI-Assisted Labeling:** They utilized artificial intelligence to pre-label their data, followed by manual correction.
* **OneDrive Synchronization:** They explicitly designed a 300GB collaborative OneDrive workflow for remote team execution.
* **Custom Metadata Python Class:** They developed a specific Python Class to manage the metadata and normalization equations for their heavily cropped/sliced images.

**Minik Şef — Unique Contributions**
* **Dual Tracking Systems:** They are the only team to use a dedicated object tracking pipeline, uniquely stacking both an AI tracker (StrongSort/osnet) and a deterministic tracker (OpenCV KCF).
* **Scene Change Detection:** They developed a custom RGB pixel variance algorithm to detect scene changes and reset their trackers.
* **Turkey-Specific Visual Targeting:** They intentionally sourced 1300 stock/drone videos specifically to teach the model local Turkish features (e.g., Getir/Yemeksepeti couriers, local trash cans). 
* **Tracker Error Control Logic:** They implemented custom programmatic rules (e.g., checking frame object counts, removing overlapping DeepSort outputs) to prevent tracking hallucination.

## E. Shared vs. Unique Approaches

**1. What all three teams did:**
* The report states that all three teams utilized YOLO-family models (YOLOR/YOLOX for Team 1, YOLOv5 for Teams 2 and 3) for primary object detection. 
* All teams augmented or expanded their datasets beyond the default competition dataset (Team 1 used VisDrone/UAVDT/GTA V; Team 2 used DOTA/VisDrone/Eradataset; Team 3 used DOTAv2/Visdrone/Stock videos).

**2. What two teams did but the third did not:**
* **VisDrone Dataset:** Both Spatium Vision and Eflatun AI utilized the VisDrone dataset (Minik Şef utilized "Visdrone" as well, so all three used it).
* **Focus on Small Objects:** Both Eflatun AI and Minik Şef explicitly highlighted strategies to deal with small objects/humans (Eflatun via slicing, Minik Şef via tracking), whereas Spatium Vision addressed human detection through dataset balance and instance segmentation.

**3. What only one team did:**
* Only Spatium Vision used Instance Segmentation and Synthetic Data (GTA V).
* Only Eflatun AI used Frame Slicing as a core pipeline mechanic.
* Only Minik Şef used Object Tracking algorithms (DeepSort/KCF).

## F. Detailed Technical Assessment

The three teams opted for entirely different engineering philosophies to solve the same problem, each with distinct technical merits based strictly on their reports:

**Spatium Vision (The Comprehensive Machine Learning Approach)**
This team relied on brute-force machine learning robustness. By combining bounding boxes with instance segmentation, they are attempting to achieve the highest pixel-level accuracy. The use of GTA V for synthetic data is a highly sophisticated approach to solving the cold-start data problem for rare edge cases. 
* *Advantage:* Highly accurate representation of objects; robust against varying shapes.
* *Disadvantage:* Very heavy computational load, requiring ensemble modeling and complex metrics (Mask-aware IoU).

**Eflatun AI (The Pre-Processing Approach)**
This team recognized that YOLO models struggle with tiny objects in high-resolution aerial imagery due to downsampling. Instead of changing the model, they changed the input via their Frame Slicer. 
* *Advantage:* Extremely fast core model (YOLOv5 at 0.027s) and a highly effective, logical solution to the small-object problem (a reported 40% increase in human detection). 
* *Disadvantage:* Pushes the computational complexity to the post-processing stage (NMS merging) and creates metadata management overhead.

**Minik Şef (The Post-Processing / Temporal Approach)**
This team assumed that no single-frame detection model is perfect and that frames will occasionally drop detections. Their solution was temporal persistence. By adding StrongSort and KCF Tracker, they rely on previous frames to predict the current frame.
* *Advantage:* Highly resilient to occlusion, motion blur, and temporary model failures. The system intelligently smooths out the video feed.
* *Disadvantage:* Trackers are notorious for ID-switching and ghosting (which the team actively had to fight using RGB scene-change scripts and overlap removal). It is also the slowest reported system (5 FPS / 0.2s per frame), as tracking adds significant overhead.

**Conclusion**
If raw accuracy and precise object boundaries are required, Spatium Vision's segmentation approach is technically superior. If detecting tiny, distant objects quickly is the priority, Eflatun AI's frame-slicing method is the most efficient engineering choice. If the output needs to be a smooth, continuous video feed without flickering detections, Minik Şef's tracking pipeline offers the most robust solution.
