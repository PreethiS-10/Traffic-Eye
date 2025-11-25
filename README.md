# Traffic-Eye: HPC-Optimized Traffic Sign Classification

🚦 **Traffic-Eye** is a high-performance AI project for traffic sign classification. It leverages custom CNN architectures and HPC optimizations for efficient and accurate predictions.

## Features
- **Custom CNN Architecture** optimized for speed and accuracy.
- **High-Performance Computing (HPC)**:
  - Mixed-precision training for faster GPU computation.
  - XLA compilation for TensorFlow graph optimization.
  - Multi-core parallel data preprocessing using `ProcessPoolExecutor`.
- **Parallel Data Pipeline**: Efficient image loading, resizing, CLAHE contrast enhancement, normalization, and caching.
- **Data Augmentation**: Random flips, rotations, brightness, contrast, and saturation adjustments.
- **Evaluation Metrics**: Accuracy, Top-3/Top-5 accuracy, per-class accuracy.
- **Visualization**: Training history for accuracy and loss curves.
- **Model Saving**: Save final trained model for deployment.

## Dataset
- The project uses a **Traffic Sign dataset** (43 classes).  
- Metadata CSV files (`Train.csv`, `Test.csv`, `Meta.csv`) are required in the dataset directory.

## Installation
```bash
git clone https://github.com/your-username/Traffic-Eye.git
cd Traffic-Eye
pip install -r requirements.txt
Usage
Set the dataset path in main():

python
Copy code
DATA_PATH = "path/to/dataset"
Run the project:

bash
Copy code
python main.py
The script performs:

Parallelized data loading and preprocessing.

Training of a custom HPC-optimized CNN.

Model evaluation and visualization of training curves.

Saves the final model in models/final_HPC_Optimized_CNN.h5.

HPC Optimizations
Mixed precision (float16) for faster GPU computation.

XLA compiler for optimized TensorFlow execution.

Multi-threading and parallel processing for data loading.

Results
High classification accuracy on test set.

Top-3 and Top-5 accuracy metrics included.

Per-class analysis for best and worst-performing classes.

Acknowledgements
Built with TensorFlow/Keras, OpenCV, NumPy, and Pandas.

Inspired by real-time traffic sign classification research.

💡 Note: This project demonstrates a complete HPC-aware AI/ML pipeline and is ideal for showcasing skills in deep learning, computer vision, and performance optimization on your resume.

pgsql
Copy code
