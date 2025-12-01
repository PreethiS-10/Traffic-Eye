import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import cv2
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import warnings
from tqdm import tqdm
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import gc

warnings.filterwarnings('ignore')

# ==================== HPC OPTIMIZATION SETUP ====================
# Enable mixed precision for faster training on modern GPUs
tf.keras.mixed_precision.set_global_policy('mixed_float16')

# Configure TensorFlow for optimal performance
tf.config.optimizer.set_jit(True)  # Enable XLA compilation
tf.config.threading.set_inter_op_parallelism_threads(mp.cpu_count())
tf.config.threading.set_intra_op_parallelism_threads(mp.cpu_count())

# Set random seeds
tf.random.set_seed(42)
np.random.seed(42)

print(f"🚀 HPC Configuration:")
print(f"   CPUs available: {mp.cpu_count()}")
print(f"   GPUs available: {len(tf.config.list_physical_devices('GPU'))}")
print(f"   Mixed precision: Enabled")
print(f"   XLA compilation: Enabled")


# ==================== PARALLEL DATA PIPELINE ====================
class HPCDataPipeline:
    def __init__(self, data_path, img_size=(64, 64), num_workers=None):
        self.data_path = data_path
        self.num_classes = 43
        self.img_size = img_size
        self.num_workers = num_workers or mp.cpu_count()
        self.class_names = self._load_class_names()

    def _load_class_names(self):
        """Load traffic sign class names"""
        names = {
            0: 'Speed limit (20km/h)', 1: 'Speed limit (30km/h)', 2: 'Speed limit (50km/h)',
            3: 'Speed limit (60km/h)', 4: 'Speed limit (70km/h)', 5: 'Speed limit (80km/h)',
            6: 'End of speed limit (80km/h)', 7: 'Speed limit (100km/h)', 8: 'Speed limit (120km/h)',
            9: 'No passing', 10: 'No passing for large vehicles', 11: 'Priority intersection',
            12: 'Priority road', 13: 'Yield', 14: 'Stop', 15: 'No vehicles',
            16: 'Vehicles over 3.5t prohibited', 17: 'No entry', 18: 'General caution',
            19: 'Dangerous curve left', 20: 'Dangerous curve right', 21: 'Double curve',
            22: 'Bumpy road', 23: 'Slippery road', 24: 'Road narrows on the right',
            25: 'Road work', 26: 'Traffic signals', 27: 'Pedestrians', 28: 'Children crossing',
            29: 'Bicycles crossing', 30: 'Beware of ice/snow', 31: 'Wild animals crossing',
            32: 'End of all limits', 33: 'Turn right ahead', 34: 'Turn left ahead',
            35: 'Ahead only', 36: 'Go straight or right', 37: 'Go straight or left',
            38: 'Keep right', 39: 'Keep left', 40: 'Roundabout mandatory',
            41: 'End of no passing', 42: 'End of no passing by vehicles over 3.5t'
        }
        return names

    def load_metadata(self):
        """Load dataset metadata"""
        self.meta = pd.read_csv(os.path.join(self.data_path, 'Meta.csv'))
        self.train = pd.read_csv(os.path.join(self.data_path, 'Train.csv'))
        self.test = pd.read_csv(os.path.join(self.data_path, 'Test.csv'))

        print("\n" + "=" * 70)
        print("📊 DATASET OVERVIEW")
        print("=" * 70)
        print(f"Training samples: {len(self.train):,}")
        print(f"Test samples: {len(self.test):,}")
        print(f"Number of classes: {self.num_classes}")

        return self.meta, self.train, self.test

    def _process_single_image(self, args):
        """Process single image (for parallel processing)"""
        img_path, class_id = args
        try:
            full_path = os.path.join(self.data_path, img_path)
            img = cv2.imread(full_path)
            if img is None:
                return None, None

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.img_size)

            # CLAHE for contrast enhancement
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            lab = cv2.merge([l, a, b])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

            # Normalize
            img = img.astype(np.float32) / 255.0

            return img, class_id
        except Exception as e:
            return None, None

    def parallel_load_data(self, df, desc="Processing"):
        """Load data in parallel using all CPU cores"""
        print(f"\n{desc} using {self.num_workers} workers...")

        # Prepare arguments
        args_list = [(row['Path'], row['ClassId']) for _, row in df.iterrows()]

        # Process in parallel
        images = []
        labels = []

        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            results = list(tqdm(
                executor.map(self._process_single_image, args_list, chunksize=100),
                total=len(args_list),
                desc=desc
            ))

        # Filter out None results
        for img, label in results:
            if img is not None:
                images.append(img)
                labels.append(label)

        return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int32)

    def load_and_preprocess_data(self, use_cache=True):
        """Load and preprocess with parallel processing and caching"""
        cache_file = f'hpc_preprocessed_{self.img_size[0]}x{self.img_size[1]}.npz'

        if use_cache and os.path.exists(cache_file):
            print(f"\n💾 Loading cached data from {cache_file}...")
            data = np.load(cache_file)
            return data['X_train'], data['X_test'], data['y_train'], data['y_test']

        print("\n" + "=" * 70)
        print("🔄 PARALLEL DATA LOADING")
        print("=" * 70)

        # Load training and test data in parallel
        X_train, y_train = self.parallel_load_data(self.train, "Training data")
        X_test, y_test = self.parallel_load_data(self.test, "Test data")

        print(f"\n✓ Training shape: {X_train.shape}")
        print(f"✓ Test shape: {X_test.shape}")

        # Cache
        if use_cache:
            print(f"\n💾 Caching to {cache_file}...")
            np.savez_compressed(cache_file, X_train=X_train, X_test=X_test,
                                y_train=y_train, y_test=y_test)

        # One-hot encode
        y_train_cat = keras.utils.to_categorical(y_train, self.num_classes)
        y_test_cat = keras.utils.to_categorical(y_test, self.num_classes)

        return X_train, X_test, y_train_cat, y_test_cat


# ==================== HARDCODED OPTIMIZED CNN ====================
def create_optimized_cnn(input_shape=(64, 64, 3), num_classes=43):
    """
    Hardcoded CNN architecture optimized for speed and accuracy
    Uses separable convolutions and efficient blocks
    """
    model = models.Sequential([
        # Input layer
        layers.Input(shape=input_shape),

        # Block 1: Initial feature extraction
        layers.Conv2D(32, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(32, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2: Separable convolutions (faster)
        layers.SeparableConv2D(64, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.SeparableConv2D(64, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 3: Deep features
        layers.SeparableConv2D(128, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.SeparableConv2D(128, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        # Global pooling instead of flatten (reduces params)
        layers.GlobalAveragePooling2D(),

        # Dense layers
        layers.Dense(256, use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),

        layers.Dense(128, use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.4),

        # Output layer (float32 for mixed precision)
        layers.Dense(num_classes, activation='softmax', dtype='float32')
    ], name='Optimized_CNN')

    return model


# ==================== HPC TRAINER ====================
class HPCTrainer:
    def __init__(self, model, model_name='Optimized_CNN'):
        self.model = model
        self.model_name = model_name
        self.history = None

    def compile_model(self, learning_rate=0.001):
        """Compile with optimized settings"""
        # Use Adam with AMSGrad for better convergence
        optimizer = keras.optimizers.Adam(
            learning_rate=learning_rate,
            amsgrad=True
        )

        # Wrap optimizer for mixed precision
        optimizer = keras.mixed_precision.LossScaleOptimizer(optimizer)

        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_acc'),
                keras.metrics.TopKCategoricalAccuracy(k=5, name='top_5_acc')
            ]
        )

        print(f"\n{'=' * 70}")
        print(f"🏗️  MODEL: {self.model_name}")
        print(f"{'=' * 70}")
        print(f"Parameters: {self.model.count_params():,}")
        print(f"Optimizer: Adam with AMSGrad")
        print(f"Mixed Precision: Enabled")

    def setup_callbacks(self):
        """Setup HPC-optimized callbacks"""
        os.makedirs('models', exist_ok=True)

        return [
            callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=12,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=4,
                min_lr=1e-7,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                f'models/best_{self.model_name}.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            callbacks.CSVLogger(f'models/training_{self.model_name}.csv'),
        ]

    def create_tf_dataset(self, X, y, batch_size, augment=False):
        """Create optimized tf.data pipeline"""
        dataset = tf.data.Dataset.from_tensor_slices((X, y))

        if augment:
            # Define augmentation function
            @tf.function
            def augment_fn(image, label):
                image = tf.image.random_brightness(image, 0.2)
                image = tf.image.random_contrast(image, 0.8, 1.2)
                image = tf.image.random_saturation(image, 0.8, 1.2)
                # Random rotation
                k = tf.random.uniform([], minval=0, maxval=4, dtype=tf.int32)
                image = tf.image.rot90(image, k=k)
                # Random flip (only vertical for traffic signs)
                image = tf.image.random_flip_left_right(image)
                image = tf.clip_by_value(image, 0.0, 1.0)
                return image, label

            dataset = dataset.map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)

        dataset = dataset.shuffle(10000)
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    def train(self, X_train, y_train, X_val, y_val,
              epochs=50, batch_size=128, use_augmentation=True):
        """HPC-optimized training"""
        print(f"\n{'=' * 70}")
        print(f"🚀 TRAINING WITH HPC OPTIMIZATION")
        print(f"{'=' * 70}")
        print(f"Training samples: {len(X_train):,}")
        print(f"Validation samples: {len(X_val):,}")
        print(f"Batch size: {batch_size}")
        print(f"Epochs: {epochs}")

        # Create optimized datasets
        train_ds = self.create_tf_dataset(X_train, y_train, batch_size, augment=use_augmentation)
        val_ds = self.create_tf_dataset(X_val, y_val, batch_size, augment=False)

        callbacks_list = self.setup_callbacks()

        # Train with optimized pipeline
        self.history = self.model.fit(
            train_ds,
            epochs=epochs,
            validation_data=val_ds,
            callbacks=callbacks_list,
            verbose=1
        )

        return self.history

    def evaluate(self, X_test, y_test, batch_size=128):
        """Fast evaluation"""
        print(f"\n{'=' * 70}")
        print(f"📊 EVALUATION")
        print(f"{'=' * 70}")

        test_ds = self.create_tf_dataset(X_test, y_test, batch_size, augment=False)

        results = self.model.evaluate(test_ds, verbose=0)

        print(f"\n✓ Test Accuracy: {results[1]:.4f} ({results[1] * 100:.2f}%)")
        print(f"✓ Top-3 Accuracy: {results[2]:.4f} ({results[2] * 100:.2f}%)")
        print(f"✓ Top-5 Accuracy: {results[3]:.4f} ({results[3] * 100:.2f}%)")
        print(f"✓ Test Loss: {results[0]:.4f}")

        # Get predictions for detailed metrics
        y_pred = self.model.predict(test_ds, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)

        # Per-class accuracy
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        per_class_acc = cm.diagonal() / cm.sum(axis=1)

        print(f"\n✓ Best class: {per_class_acc.argmax()} ({per_class_acc.max():.4f})")
        print(f"✓ Worst class: {per_class_acc.argmin()} ({per_class_acc.min():.4f})")
        print(f"✓ Mean per-class: {per_class_acc.mean():.4f}")

        return results


# ==================== VISUALIZATION ====================
def plot_training_history(history, model_name):
    """Plot training curves"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history['loss'], label='Train', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f'Training History - {model_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'models/history_{model_name}.png', dpi=150, bbox_inches='tight')
    plt.show()


# ==================== MAIN ====================
def main():
    # Configuration
    DATA_PATH = "C:/Users/Preethi Senthilkumar/Downloads/archive (1)"
    IMG_SIZE = (64, 64)
    BATCH_SIZE = 128  # Larger batch size for HPC
    EPOCHS = 50

    print("\n" + "=" * 70)
    print("🚦 HPC-OPTIMIZED TRAFFIC SIGN CLASSIFICATION")
    print("=" * 70)

    # Initialize pipeline
    pipeline = HPCDataPipeline(DATA_PATH, img_size=IMG_SIZE)
    meta, train_df, test_df = pipeline.load_metadata()

    # Load data with parallel processing
    X_train, X_test, y_train, y_test = pipeline.load_and_preprocess_data(use_cache=True)

    # Split validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42,
        stratify=np.argmax(y_train, axis=1)
    )

    print(f"\n✓ Train: {X_train.shape[0]:,}")
    print(f"✓ Val: {X_val.shape[0]:,}")
    print(f"✓ Test: {X_test.shape[0]:,}")

    # Clean up memory
    gc.collect()

    # Create hardcoded model
    model = create_optimized_cnn(input_shape=(*IMG_SIZE, 3), num_classes=43)

    # Initialize trainer
    trainer = HPCTrainer(model, 'HPC_Optimized_CNN')
    trainer.compile_model(learning_rate=0.001)

    # Train
    history = trainer.train(
        X_train, y_train, X_val, y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        use_augmentation=True
    )

    # Evaluate
    trainer.evaluate(X_test, y_test, batch_size=BATCH_SIZE)

    # Visualize
    plot_training_history(history, trainer.model_name)

    # Save model
    model.save(f'models/final_{trainer.model_name}.h5')
    print(f"\n✓ Model saved: models/final_{trainer.model_name}.h5")

    print("\n" + "=" * 70)
    print("✅ HPC TRAINING COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()