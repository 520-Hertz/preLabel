# Hybrid Label Qt

A PyQt5-based hybrid image annotation tool with YOLO model pre-labeling and manual annotation editing.

## Features

- **YOLO Pre-labeling**: Automatic image annotation using Ultralytics YOLO models
- **Manual Annotation Editing**: Draw, move, resize, and delete bounding boxes
- **YOLO Format Import/Export**: Full support for reading and writing YOLO txt label files
- **Batch Pre-labeling**: Pre-label multiple images in batch
- **Class Mapping**: Intelligent mapping between model classes and project classes
- **Dataset Splitting**: Split datasets into training, validation, and test sets
- **Sample Export**: Export balanced sampled datasets
- **Label Remapping**: Convert labels between different class systems

## Requirements

- Python >= 3.9
- PyQt5
- ultralytics (optional, for pre-labeling)

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd hybrid_label_qt

# Install dependencies
pip install PyQt5
pip install ultralytics  # Optional, for YOLO pre-labeling
```

## Quick Start

### Basic Usage

```bash
python main.py --images-dir /path/to/images --classes classes.txt
```

### Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--images-dir` | Images directory (required) | - |
| `--labels-dir` | Labels directory | `<images-dir>/../labels` |
| `--classes` | Path to classes.txt | `<images-dir>/../classes.txt` |
| `--model` | Initial model path (.pt) | None |
| `--device` | Inference device (cpu or GPU ID) | `0` |

### Examples

```bash
# Use default configuration
python main.py --images-dir ./data/images

# Specify all parameters
python main.py \
  --images-dir ./data/images \
  --labels-dir ./data/labels \
  --classes ./data/classes.txt \
  --model ./weights/yolov8n.pt \
  --device cpu
```

## Directory Structure

```
project/
├── main.py                 # Application entry point
├── main_window.py          # Main window UI
├── canvas.py               # Annotation canvas component
├── app_types.py            # Data type definitions
├── io_utils.py             # File I/O utilities
├── prelabel_worker.py      # Pre-labeling worker thread
├── dataset_splitter.py     # Dataset splitting module
├── dataset_split_dialog.py # Dataset split dialog
├── classes.txt             # Class list file
├── images/                 # Images directory
└── labels/                 # YOLO labels directory
```

### classes.txt Format

One class name per line:

```
person
car
dog
cat
```

### YOLO Label Format

One bounding box per line: `class_id cx cy w h` (normalized coordinates)

```
0 0.5 0.5 0.2 0.3
1 0.3 0.7 0.15 0.25
```

## Main Features

### 1. Pre-labeling

- Load YOLO models for automatic annotation
- Select specific classes for annotation
- Option to annotate only unlabeled images
- Configurable confidence threshold

### 2. Annotation Editing

- **Draw**: Drag mouse to draw new bounding boxes
- **Move**: Drag selected boxes to move
- **Resize**: Drag control points on box edges to resize
- **Delete**: Press Delete key to remove selected boxes
- **Class Switch**: Change annotation class via dropdown menu

### 3. Dataset Management

- **Dataset Splitting**: Random split into train/val/test sets by ratio
- **Sample Export**: Balanced sampling and class-filtered export
- **Label Remapping**: Convert labels between different class systems

### 4. Keyboard Shortcuts

| Shortcut  | Action |
|-----------|--------|
| `←` / `→` | Previous/Next image |
| `Delete`  | Delete selected bounding box |
| `Ctrl+S`  | Save current annotation |
| `Ctrl+O`  | Open images directory |
| `Ctrl+Q`  | Quit application |
 | `p`       | Pre-labeled  |

## Development

### Project Structure

- `app_types.py` - Core data types (AnnotationBox, ImageState)
- `canvas.py` - Image annotation canvas, handles mouse interaction and rendering
- `io_utils.py` - YOLO format file I/O utility functions
- `main_window.py` - Main window UI and business logic
- `prelabel_worker.py` - Background pre-labeling thread to avoid UI blocking
- `dataset_splitter.py` - Dataset splitting and sampling algorithms
- `dataset_split_dialog.py` - Dataset split configuration dialog

### Adding New Features

1. Add new menu items or toolbar buttons in `main_window.py`
2. Extend annotation functionality in `canvas.py` (if needed)
3. Add new file handling functions in `io_utils.py` (if needed)

## Notes

- Ensure filenames in images and labels directories match one-to-one
- Class order in classes.txt must match YOLO model output
- Large images may affect rendering performance
- CUDA version of PyTorch required for GPU pre-labeling


