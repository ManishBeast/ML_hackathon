# Jigsaw Puzzle Solver using Deep Learning

This project implements a **Deep Learning-based jigsaw puzzle solver** using TensorFlow and Keras.  
The model learns to predict the correct tile order of shuffled image pieces (3*3 grid).


# Dataset

- **Source:** [Jigsaw Puzzle Dataset on Kaggle](https://www.kaggle.com/datasets/shivajbd/jigsawpuzzle)  
- **Download automatically** via Kaggle API using the provided `kaggle.json` key.

The dataset contains:
- Images divided into 3*3 tiles
- A CSV file (`train.csv`) mapping image filenames to their correct label order.

## Setup

### 1. Environment
This project was originally run on **Google Colab**.  
Install dependencies and authenticate with Kaggle:

```bash
!pip install kaggle --quiet
from google.colab import files
files.upload()  # upload your kaggle.json file
!mkdir ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
```

### 2. Download and Extract Dataset

```bash
!kaggle datasets download -d 'shivajbd/jigsawpuzzle'
!unzip jigsawpuzzle.zip
```


## Model Architecture

The model is designed to learn **tile embeddings** and their **spatial relationships** using CNN and LSTM layers.

### Key Components:
1. **Tile Encoder Block**
   - Convolutional layers with ReLU activations
   - Max pooling
   - Global average pooling for feature extraction

2. **Relational Layer**
   - LSTM layer processes sequence of tile embeddings to learn positional relationships.

3. **Output Head**
   - TimeDistributed Dense layer with softmax activation to predict correct tile positions.

### Summary
```python
model = build_jigsaw_model()
model.summary()
```


## Data Pipeline

### Image Splitting
Each image is split into **9 equal tiles (3*3)**:
```python
def split_image_into_tiles(img, img_size=(128,128)):
    ...
```

### Data Generator
Generates batches of (tiles, labels):
```python
def puzzle_generator(df, img_dir, batch_size=32):
    ...
```

## Training

Train the model using a generator:
```python
train_gen = puzzle_generator(df, IMG_DIR, batch_size=32)
steps_per_epoch = len(df) // 32
model.fit(train_gen, steps_per_epoch=steps_per_epoch, epochs=45)
```

**Hyperparameters:**
| Parameter | Value |
|------------|--------|
| Image Size | 128*128 |
| Tiles per Image | 9 |
| Batch Size | 32 |
| Epochs | 45 |
| Embedding Dim | 128 |


## Output

The model learns to:
- Represent image tiles as embeddings.
- Predict their correct spatial order.
- Achieve increasing accuracy over epochs on shuffled puzzles.

## Dependencies

- Python 3.x  
- TensorFlow / Keras  
- NumPy  
- Pandas  
- OpenCV  
- Kaggle API

Install using:
```bash
pip install tensorflow pandas numpy opencv-python kaggle
```

## License

This project is for educational and research purposes.


## Author

Developed in **Google Colab**  
Original notebook link: [Google Drive Notebook](https://colab.research.google.com/drive/1HjxIK3KMxeUrXr9DxG5PgTUuErb4Sf43)
