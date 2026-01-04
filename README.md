# Image Restoration Strategies

This project implements and evaluates 10 different image restoration strategies for historical grayscale images. Each strategy combines image enhancement, colorization, and segmentation techniques to restore and analyze historical or degraded images.

## Project Overview

The project applies various image processing pipelines to grayscale input images, where each strategy consists of:

1. **Enhancement**: Pre-processing techniques (CLAHE, bilateral filtering, sharpening, etc.)
2. **Colorization**: Deep learning-based colorization using ECCV16 or SIGGRAPH17 models
3. **Segmentation**: Mean-Shift segmentation to identify distinct regions

The strategies are designed to evaluate different combinations of enhancement and colorization methods to determine optimal restoration approaches.

## System Requirements

**Note**: This project was developed and tested on Windows 11 Laptop with the following specifications:

- **Operating System**: Windows 11 (10.0.26200)
- **Processor**: ARMv8 (64-bit) Family 8 Model 1 Revision 201, Qualcomm Technologies Inc
- **Machine**: ARM64
- **Architecture**: 64-bit
- **CPU Cores (Physical)**: 12
- **CPU Cores (Logical)**: 12
- **Total RAM**: 15.61 GB

With these system specifications, running the whole code for this projects can take between 1 to 2 hours.

## Getting Started

### Clone the Repository

Clone this repository to your local machine:

```bash
git clone https://github.com/jayjkb/UDA-FinalProject.git
cd UDA-FinalProject
```

## Installation

### 1. Create Conda Environment

Create a new conda environment with Python 3.13 and no default packages:

```bash
conda create -n image-restoration python=3.13 --no-default-packages -y
```

Activate the environment:

```bash
conda activate image-restoration
```

### 2. Install Python Dependencies

Install all required Python packages from `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 3. External Dependencies

The project uses two external repositories that are already included in the project:

#### Colorization Repository (`lib/colorization_repo/`)

- **Source**: [richzhang/colorization](https://github.com/richzhang/colorization)
- **Purpose**: Provides ECCV16 and SIGGRAPH17 colorization models
- **Status**: Already installed in `lib/colorization_repo/`
- **Models**: Pre-trained PyTorch models for automatic image colorization

#### Real-ESRGAN Repository (`lib/realesrgan_repo/`)

- **Source**: [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- **Purpose**: Provides super-resolution capabilities via executable
- **Status**: Already installed in `lib/realesrgan_repo/`
- **Executable**: `realesrgan-ncnn-vulkan.exe` (portable, no CUDA required)
- **Models**: Included in `lib/realesrgan_repo/models/`

**Note**: These dependencies are pre-installed and should work out of the box. No additional installation steps are required.

## Usage

### Running the Strategies

1. **Input Images**: Input images are in the `dataset/` folder with names matching the pattern `Input*.jpeg` (e.g., `Input1.jpeg`, `Input2.jpeg`, etc.).
2. **Run the Strategies Notebook**: Open and execute `run_strategies.ipynb` (before execution you might get prompted to allow the installation of `ipykernel`, which you should accept):

   - The notebook will process all input images through all 10 strategies
   - Results are saved in `outputs/strategy{1-10}/` folders
   - Each output contains a comparison image showing: original → colorized → segmented overlay
3. **Visualize Results**: Open and execute `visualize_strategies.ipynb`:

   - This notebook provides visualization and analysis of the results
   - Compare different strategies side-by-side
   - Analyze segmentation quality and colorization results

## Project Structure

```
.
├── dataset/              # Input grayscale images
├── lib/                  # Core processing modules
│   ├── colorization.py   # Colorization wrapper functions
│   ├── enhancement.py    # Image enhancement functions
│   ├── scaling.py        # Image scaling functions
│   ├── segmentation.py   # Segmentation functions
│   ├── utils.py          # Utility functions
│   ├── colorization_repo/ # External colorization repository
│   └── realesrgan_repo/   # External Real-ESRGAN repository
├── outputs/              # Generated results (organized by strategy)
├── run_strategies.ipynb  # Main execution notebook
├── visualize_strategies.ipynb  # Visualization notebook
└── requirements.txt      # Python dependencies
```

## Output Format

Each strategy generates comparison images saved as PNG files in the format:

```
outputs/strategy{N}/{InputName}_Output_Comparison.png
```

Each comparison image shows three panels side-by-side:

- **Left**: Original grayscale image
- **Middle**: Colorized result
- **Right**: Colorized image with segmentation overlay

## Notes

- Processing time varies depending on image size and strategy complexity
- Colorization models automatically use GPU if available, otherwise fall back to CPU
- Some strategies may produce warnings about color space conversions. These can be ignored.
