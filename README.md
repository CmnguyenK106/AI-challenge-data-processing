# AI Challenge 2025 Data Processing

This repository contains the data processing layer for AI Challenge 2025. It turns raw video assets into three downstream data products used by the challenge workflow:

1. Query keyframes extracted from videos.
2. CLIP-style vector features merged into a FAISS search index.
3. Video metadata and object-detection annotations loaded into PostgreSQL.

The repository is organized as a small pipeline rather than a single application. Each folder covers one stage of the preprocessing flow and can be run independently.

## Repository Layout

- `extract-keyframes/` - notebook for extracting representative keyframes from videos using TransNetV2. The extracted frames are the queryable visual samples used by the next stages.
- `handle-vectors/` - notebook for loading many `.npy` feature files, normalizing them, merging them into a FAISS vector database, and exporting lookup metadata and dataset statistics.
- `metadata-handle/` - Python pipeline for ingesting video metadata and Fast R-CNN object-detection JSON files into PostgreSQL with PostGIS support.

Sample data is included in the workspace to illustrate the expected inputs:

- `handle-vectors/clip-32-features-example/` contains example vector files such as `L21_V001.npy`.
- `metadata-handle/Media-info/` contains per-video metadata JSON files.
- `metadata-handle/Object-info/` contains per-video folders with per-keyframe object detection JSON files.

## End-to-End Flow

The intended processing sequence is:

1. Extract keyframes from videos with TransNetV2 in `extract-keyframes/`.
2. Convert visual features into searchable vectors in `handle-vectors/`.
3. Load metadata and detection annotations into PostgreSQL in `metadata-handle/`.

The three stages together prepare the dataset for retrieval, analysis, and downstream search or evaluation tasks.

## 1. Keyframe Extraction

The `extract-keyframes/` notebook is the first preprocessing step. It is used to identify representative keyframes from each source video so the challenge can build queryable visual inputs.

### Purpose

- Detect scene or shot boundaries.
- Extract frames that best represent each video segment.
- Produce keyframes that can be reused by later processing stages.

### Expected Output

- A set of extracted keyframe images or frame references, depending on the notebook configuration.
- These outputs are typically organized by video name so later stages can align metadata and vectors consistently.

### Notes

- The notebook is intended to run in a Python notebook environment.
- If your local copy uses TransNetV2 weights or auxiliary dependencies, install them before running the notebook cells.

## 2. Vector Handling and FAISS Indexing

The `handle-vectors/Handle_vector.ipynb` notebook builds a FAISS-backed vector search dataset from multiple `.npy` files.

### What the code does

The notebook defines a `FAISSVideoDatasetBuilder` that:

- Discovers `.npy` files in a dataset folder.
- Validates that each file contains 2D vectors with 512 dimensions.
- Converts vectors to `float32` and L2-normalizes them.
- Concatenates all vectors into one matrix.
- Builds a `faiss.IndexFlatIP` index for cosine-style similarity search on normalized vectors.
- Writes the FAISS index to disk as `vectors.faiss`.
- Saves supporting JSON files:
  - `video_registry.json`
  - `vector_mapping.json`
  - `lookup_tables.json`
  - `faiss_config.json`
  - `dataset_stats.json`

### Search utilities

The notebook also provides helper functions to:

- Run a test search with a random or supplied query vector.
- Search for similar keyframes using a selected video name and keyframe index.

### Expected Input

- One `.npy` file per video, with shape `(n, 512)` where `n` is the number of keyframes.
- Vector data should already represent the desired clip-32 features or equivalent embedding output.

### Expected Output

- A FAISS index file for retrieval.
- Metadata files that map global vector IDs back to video names and keyframe indices.
- Dataset statistics for validation and reporting.

## 3. Metadata and Object Detection Ingestion

The `metadata-handle/pipeline.py` script loads video metadata and object detections into PostgreSQL.

### What the code does

The pipeline:

- Connects to PostgreSQL using `psycopg2`.
- Enables the `postgis` extension.
- Creates and maintains four tables:
  - `videos`
  - `keyframes`
  - `object_classes`
  - `object_detections`
- Loads per-video metadata from JSON files.
- Loads per-keyframe object-detection JSON files.
- Inserts detections with bounding-box geometry, area, and center coordinates.
- Updates per-video keyframe counts.
- Prints database statistics after ingestion.

### Database Model

The schema is designed to store:

- Video-level metadata such as author, channel information, title, description, keywords, and publish date.
- Keyframe-level counts per video.
- Object class definitions with stable class codes.
- Detection-level records, including confidence scores and bounding-box geometry.

### Input Layout

The code supports a structured layout where:

- One folder contains video metadata JSON files, for example `L21_V001.json`.
- Another folder contains subdirectories per video, each with keyframe-level detection JSON files.

The included sample data follows this pattern under `metadata-handle/Media-info/` and `metadata-handle/Object-info/`.

### Spatial Support

The detection table stores geometry using PostGIS so bounding boxes can be queried spatially later.

## Requirements

Typical dependencies across the repository include:

- Python 3.10 or newer.
- `numpy`
- `faiss-cpu`
- `tqdm`
- `psycopg2-binary` or `psycopg2`
- Jupyter Notebook / VS Code notebooks
- PostgreSQL with PostGIS enabled for the metadata pipeline

If you are running the notebooks locally, install the dependencies in the active environment before execution.

## Quick Start

### 1. Clone and open the repository

```bash
git clone https://github.com/<your-org>/<your-repo>.git
cd <your-repo>
```

### 2. Process keyframes

Open `extract-keyframes/extract_keyframes.ipynb`, update the video input paths, and run the notebook cells in order.

### 3. Build the FAISS vector index

Open `handle-vectors/Handle_vector.ipynb`, point the notebook to your folder of `.npy` feature files, and run the pipeline cell that builds the dataset.

The notebook will generate the FAISS index and JSON metadata files in the configured output folder.

### 4. Load metadata into PostgreSQL

Open `metadata-handle/pipeline.py`, update the database credentials and local dataset paths, then run the pipeline.

The script will create the schema, ingest metadata, ingest detections, and print summary statistics.

## Configuration Hints

- Update hard-coded local paths before running on a different machine.
- Confirm that each `.npy` file contains 512-dimensional vectors before building the FAISS index.
- Make sure PostgreSQL can load the `postgis` extension before running the metadata pipeline.
- If you use your own dataset layout, keep the video-name mapping consistent across keyframes, vectors, and metadata.

## Outputs

After a successful run, you should have:

- Extracted keyframes for query and retrieval use.
- A FAISS index plus lookup tables and dataset statistics.
- PostgreSQL tables populated with videos, keyframes, object classes, and object detections.

## Troubleshooting

- If the vector builder reports missing `.npy` files, verify the input folder path and file extensions.
- If FAISS search results do not map back to metadata, confirm that the JSON lookup files were generated from the same build.
- If the metadata pipeline fails at schema creation, verify the PostgreSQL user permissions and PostGIS installation.
- If keyframe ingestion does not match the intended video, check the directory naming convention and JSON file naming scheme.

## Project Scope

This repository is focused on data preparation only. It does not contain model training or inference logic for the final challenge system.
