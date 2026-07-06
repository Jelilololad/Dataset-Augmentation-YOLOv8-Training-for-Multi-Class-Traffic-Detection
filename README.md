# Dataset-Augmentation-YOLOv8-Training-for-Multi-Class-Traffic-Detection
Implemented a full YOLOv8 training and augmentation workflow on the Dhaka AI traffic dataset, covering 21 custom object classes (e.g., bus, car, rickshaw, motorbike). Loaded pretrained YOLOv8 weights and executed controlled training runs, inspecting internal dataloaders and augmentation pipelines to understand how Ultralytics applies mosaic, color jitter, flips, and geometric transforms during training.

Key contributions:

Model Training & Introspection: Loaded saved YOLOv8 weights (best.pt), executed controlled 1‑epoch training to initialize dataloaders, and analyzed batch structure (img, bboxes, cls, batch_idx) to understand how YOLO processes augmented samples.

Augmentation Analysis: Visualized YOLO’s built‑in augmentation by comparing distorted training batches with original images, confirming mosaic and mixed‑image augmentation strategies.

Torchvision v2 Augmentation: Used Torchvision v2 transforms (ToImage, geometric transforms) to build custom augmentation pipelines for non‑YOLO workflows.

Label Parsing & Normalized BBoxes: Loaded YOLO‑format labels (class, x_center, y_center, width, height) and converted them into tensors for downstream processing.

Custom Visualization Tools: Implemented a bounding‑box plotting utility using Ultralytics’ plot_images to inspect augmented samples and validate annotation integrity.

Tools & Skills:

Python, PyTorch, Torchvision v2, Ultralytics YOLOv8

Data augmentation, bounding‑box parsing, dataloader debugging

Real‑time CV pipeline development, multi‑class object detection

This project demonstrates practical computer vision engineering — from dataset preparation and augmentation to model training, introspection, and visualization — essential for building robust detection systems in real‑world environments.
