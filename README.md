# Video Transcript

A Python-based video OCR (Optical Character Recognition) tool that extracts text from video frames and exports results in multiple formats (HTML, Parquet, or plain text).

## Overview

This project processes video files by extracting frames at regular intervals, performing OCR on each frame, and outputting the detected text with timestamps and geometric information. It's particularly useful for extracting text from presentations, tutorials, or any video content with readable text.

## Features

- **Frame Extraction**: Intelligently extracts video frames based on time intervals and visual differences
- **OCR Processing**: Uses `python-doctr` with PyTorch for accurate text recognition
- **Multiple Output Formats**:
  - HTML with structured OCR data and timestamps
  - Parquet files for data analysis
  - Plain text output
- **Video Preprocessing**:
  - Customizable frame cropping
  - Start/end time selection
  - Delta-based frame filtering (skip similar frames)
- **Modal Deployment**: Ready-to-deploy serverless API using Modal
- **Web UI**: Nuxt-based control interface (in development)

## Installation
### Prerequisites
- Python 3.12+
- FFmpeg
- Poetry

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd videotranscript
```

2. Install dependencies:
```bash
poetry install
```

3. Activate virtual environment:
```bash
poetry shell
```

## Usage

### CLI

Basic usage:
```bash
python -m chatwithvideo.main <video-file>
```

Advanced options:
```bash
python -m chatwithvideo.main video.mp4 \
  --interval-time 1 \                    # Frame interval in seconds
  --max-frames 5000 \                    # Maximum frames to process
  --output result.html \                  # Output file (html/parquet/txt)
  --start-at "00:01:30" \                # Start time
  --end-at "00:05:00" \                  # End time
  --crop "100,100,800,600" \             # Crop region (x,y,width,height)
  --preview                               # Show frames during processing
```

### Output Formats

**HTML Output**:
```bash
python -m chatwithvideo.main  video.mp4 --output result.html
```
Generates structured HTML with OCR data, bounding boxes, and confidence scores.

**Parquet Output**:
```bash
python -m chatwithvideo.main  video.mp4 --output result.parquet
```
Creates a tabular dataset with columns: frame_no, timestamp, block_no, line_no, word, word_geometry, confidence.

**Text Output**:
```bash
python -m chatwithvideo.main video.mp4 --output result.txt
```
Plain text with frame timestamps.

### Modal Deployment

Deploy to Modal for serverless processing:

```bash
make modal/deploy
```

API endpoints:
- `POST /api/v1/file/{id}/upload` - Upload video file
- `POST /api/v1/file/{id}/transcribe` - Start OCR processing
 
## Configuration

### Cropping

Crop a specific region (accepts pixels or normalized coordinates):
```bash
--crop "0.1,0.1,0.8,0.8"  # Normalized (10% offset, 80% width/height)
--crop "100,100,800,600"   # Absolute pixels
```

### Frame Filtering

Control which frames to process:
- `--interval-time`: Frame sampling rate (default: 1 second)
- `--difference-threshold`: Minimum visual difference between frames (default: 0.25)
- `--max-frames`: Maximum number of frames to process

## Dependencies

Key libraries:
- **OCR**: `python-doctr` (PyTorch-based)
- **Video Processing**: `ffmpeg-python`
- **Web Framework**: `FastAPI`
- **Deployment**: `Modal`
- **Data Processing**: `pandas`, `pyarrow`, `duckdb`

## Development

### Control UI

The Nuxt.js web interface is under development:
```bash
cd control-ui
yarn install
yarn dev
```

## License

[Specify your license]

