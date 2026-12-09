# Human Action Recognition on KTH

**Project year: 2021 · Manipal University Jaipur**

A MATLAB reconstruction of a B.Tech project for recognizing six human actions from video: boxing, hand clapping, hand waving, jogging, running, and walking. The implementation uses interest-point features with KNN or SVM classifiers.

Developed with Anavi Malhotra, Bhavya Sharma, and Piyush Jaiswal under the guidance of Mr. Nikhil Vivek Shrivas. The reconstruction is based on the original project report.

## Demo

https://github.com/user-attachments/assets/ee4aaa0e-1ed3-4c4e-97d9-f2da7e590526

Six fixed test clips from person 02, scenario d1, shown with their saved whole-video SVM predictions. The recording includes the running-to-jogging error: five of six demo clips are correct. [Still preview](results/action_demo.png) · [Clip details](results/action_demo_cases.csv).

## High-level architecture

```mermaid
flowchart LR
    V[Input video] --> P[Frame preprocessing]
    P --> H[Per-frame Harris features]
    H --> K[1-NN classification]
    K --> Vote[Frame majority vote]
    Vote --> A[Action label]
    P --> S[Space-time points and HOG/HOF]
    S --> B[Bag-of-words video histogram]
    B --> C[5-NN or linear SVM]
    C --> A
```

The frame-based path uses the 40 strongest Harris responses from each of the first 30 frames. The motion-based path combines appearance and motion descriptors into a 1,000-word histogram per video. Its visual vocabulary and classifiers are fitted on training subjects only.

## Dataset

The [KTH Action Database](https://www.csc.kth.se/cvap/actions/) contains recordings of 25 subjects performing six actions in four scenarios: outdoors, scale variation, different clothes, and indoors.

This implementation uses **599 AVI files**:

- **383 training videos** from 16 training/validation subjects.
- **216 test videos** from nine separate subjects: 2, 3, 5–10, and 22.
- No subject appears in both sets.

Evaluation treats each whole AVI file as one example; it does not use the official 2,391-subsequence evaluation unit. The dataset is downloaded separately.

## File structure

```text
.
├── kth_config.m             # Dataset path, labels, parameters, and subject split
├── To_Train.m               # Extract frame features and prepare training data
├── Recognize.m              # Recognize a selected video with frame-based KNN
├── performance.m            # Evaluate the frame-based classifier
├── compare_protocols.m      # Evaluate alternative data-splitting protocols
├── STIP.m                   # Per-frame Harris corner detector
├── video_features.m         # Build per-frame feature vectors
├── il_rgb2gray.m             # Grayscale conversion
├── showellipticfeatures.m   # Display detected interest points
├── improved/
│   ├── improved_config.m    # Motion descriptor and vocabulary settings
│   ├── stip_features.m      # Space-time detector and HOG/HOF descriptors
│   ├── bow_histogram.m      # Encode a video with the visual vocabulary
│   ├── extract_all.m        # Extract descriptors for the dataset
│   ├── train_and_evaluate.m # Train and evaluate the motion-based classifiers
│   └── results/            # Motion-based accuracy and confusion matrix
├── tools/record_demo.py    # Record test clips with saved SVM predictions
└── results/                # Frame-based results and verified predictions
```

## How to run

**Requirements:** MATLAB, Image Processing Toolbox, and Statistics and Machine Learning Toolbox. The motion-training scripts also use Parallel Computing Toolbox.

Download and extract the six action archives from the [dataset page](https://www.csc.kth.se/cvap/actions/). Arrange them beside this repository:

```text
parent-folder/
├── KTH-Human-Action-Recognition/
└── KTH-dataset/
    ├── boxing/
    ├── handclapping/
    ├── handwaving/
    ├── jogging/
    ├── running/
    └── walking/
```

Set `cfg.datasetDir` in `kth_config.m` if your dataset is elsewhere. Open the repository root in MATLAB.

**Frame-based recognition:**

```matlab
To_Train       % Create feature cache and training data
performance    % Evaluate on the test subjects
Recognize      % Select a video and display its predicted action
```

**Motion-based training and evaluation:**

```matlab
addpath('improved');
extract_all
train_and_evaluate
```

Generated feature caches and models are stored as MAT files. Each evaluation saves accuracy and a confusion matrix in its corresponding `results/` folder.

To reproduce the recording with Python, Pillow, and FFmpeg:

```bash
python tools/record_demo.py --dataset ../KTH-dataset
```

## Results

Video-level classification on **216 test videos from unseen subjects**:

| Method | Correct videos | Accuracy |
|---|---:|---:|
| Per-frame Harris + 1-NN with majority vote | 79 / 216 | 36.6% |
| Space-time HOG/HOF + bag-of-words + 5-NN | 187 / 216 | 86.6% |
| Space-time HOG/HOF + bag-of-words + linear SVM | 187 / 216 | 86.6% |

[Metrics](results/evaluation.csv) · [Per-video predictions](results/predictions.csv)

![Motion-based SVM confusion matrix](results/motion_confusion_matrix.png)

Results apply to the whole-video split described above. Background, viewpoint, and recording conditions can affect predictions; these figures do not establish accuracy on unrelated videos.
