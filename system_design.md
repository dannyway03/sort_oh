# System Design Document: SORT-OH (SORT with Occlusion Handling)

> A Multi-Object Tracking system based on the SORT (Simple Online and Realtime Tracking) algorithm with enhanced
> occlusion handling for the MOT17 benchmark dataset.

---

## Table of Contents

- [1. Introduction](#1-introduction)
- [2. Architecture Overview](#2-architecture-overview)
- [3. Component Architecture](#3-component-architecture)
    - [3.1 Main Application (`tracker_app.py`)](#31-main-application-tracker_apppy)
    - [3.2 Tracker Core (`libs/tracker.py`)](#32-tracker-core-libstrackerpy)
    - [3.3 Association Module (`libs/association.py`)](#33-association-module-libsassociationpy)
    - [3.4 Cost Calculation (`libs/calculate_cost.py`)](#34-cost-calculation-libscalculate_costpy)
    - [3.5 Kalman Filter Tracker (`libs/kalman_tracker.py`)](#35-kalman-filter-tracker-libskalman_trackerpy)
    - [3.6 Coordinate Conversion (`libs/convert.py`)](#36-coordinate-conversion-libsconvertpy)
    - [3.7 Visualization (`libs/visualization.py`)](#37-visualization-libsvisualizationpy)
- [4. UML Class Diagram](#4-uml-class-diagram)
- [5. Data Flow Diagram](#5-data-flow-diagram)
- [6. Per-Frame Processing Sequence](#6-per-frame-processing-sequence)
- [7. Tracker Lifecycle State Machine](#7-tracker-lifecycle-state-machine)
- [8. Occlusion Handling](#8-occlusion-handling)
- [9. Cost Matrix Computation](#9-cost-matrix-computation)
- [10. Kalman Filter Details](#10-kalman-filter-details)
- [11. New Tracker Discovery (3-Frame Verification)](#11-new-tracker-discovery-3-frame-verification)
- [12. Matching Strategy](#12-matching-strategy)
- [13. Output Format](#13-output-format)
- [14. Dependencies and Configuration](#14-dependencies-and-configuration)
- [15. Future Work](#15-future-work)
- [16. References](#16-references)

---

## 1. Introduction

This document describes the architecture and design of **SORT-OH**, a multi-object tracking (MOT) system that extends
the classic SORT algorithm with robust occlusion handling. The system processes video sequences from the MOT17 dataset,
using YOLOX object detections as input, and outputs tracked object trajectories in the standard MOT challenge format.

**Key Enhancements over Baseline SORT:**

- Extended IOU matching for occluded trackers
- 3-frame verification for initializing new tracks (reduces false positives)
- Adaptive occlusion confidence scoring
- Separate width/height extension for occlusion handling
- Area-based cost in the association matrix

---

## 2. Architecture Overview

The system follows a **pipeline architecture** with modular components. Below is the high-level component relationship:

```mermaid
graph TB
    subgraph "Input Layer"
        A[MOT17 Dataset<br/>Detection Files]
        B[MOT17 Dataset<br/>Ground Truth Files]
    end

    subgraph "Core Processing"
        C[tracker_app.py<br/>Main Orchestrator]
        D[Sort_OH<br/>Tracker Core]
        E[Association Module<br/>Data Association]
        F[Cost Calculation<br/>IOU / Cost Matrices]
        G[KalmanBoxTracker<br/>State Estimation]
        H[Coordinate Conversion<br/>BBox Format]
    end

    subgraph "Output Layer"
        I[Visualization Module<br/>Rendering + Video]
        J[MOT-Format<br/>Result Files]
    end

    A -->|detections| C
    B -->|ground truth| C
    C -->|per-frame dets| D
    D -->|predict + update| G
    D -->|matching request| E
    E -->|cost matrix| F
    G -->|state format| H
    D -->|tracked objects| C
    C -->|tracking results| I
    I --> J
```

---

## 3. Component Architecture

### 3.1 Main Application (`tracker_app.py`)

**Role:** Orchestrator — coordinates the entire tracking pipeline across all MOT17 sequences.

**Responsibilities:**

- Parses command-line arguments (display mode)
- Loads detection and ground truth files for each sequence
- Filters low-confidence detections (threshold: 0.3)
- Converts bounding boxes from `[x1, y1, w, h]` to `[x1, y1, x2, y2]` format
- Iterates frame-by-frame, calling `Sort_OH.update()`
- Writes results to output files in MOT format
- Triggers visualization for each frame
- Tracks performance metrics (FPS, total time)

**Key Configuration:**

- `conf_trgt = 0.35` — minimum confidence for occluded trackers
- `conf_objt = 0.75` — minimum confidence for standalone objects
- Detection threshold: `0.3` (pre-filter before tracker)

```mermaid
flowchart LR
    subgraph tracker_app.py [Main Application Loop]
        direction TB
        L1[Load seq dets & gt]
        L2[Init Sort_OH]
        L3[Frame loop]
        L4[Filter low-conf dets]
        L5[Convert bbox format]
        L6[Call tracker.update]
        L7[Write output file]
        L8[Visualize frame]
    end

    L1 --> L2 --> L3 --> L4 --> L5 --> L6 --> L7 --> L8 --> L3
```

---

### 3.2 Tracker Core (`libs/tracker.py`)

**Role:** Central tracking logic — maintains all active trackers and orchestrates per-frame updates.

**Class: `Sort_OH`**

**Key Attributes:**
| Attribute | Type | Description |
|---|---|---|
| `max_age` | int | Maximum frames a tracker can go unmatched (default: 3) |
| `min_hits` | int | Minimum frames before new trackers are created via 3-frame verification (default: 3) |
| `trackers` | list[KalmanBoxTracker] | Active tracker instances |
| `unmatched` | list[ndarray] | Unmatched detections in current frame |
| `unmatched_before` | list[ndarray] | Unmatched detections in previous frame |
| `unmatched_before_before` | list[ndarray] | Unmatched detections two frames ago |
| `area_avg_array` | list[float] | History of average tracker area |
| `conf_trgt` | float | Occluded tracker confidence threshold |
| `conf_objt` | float | Object confidence threshold |

**Key Method: `update(dets, gts)`**

Processing steps:

```mermaid
flowchart TD
    U1["1. Predict all trackers<br/>(Kalman predict)"] 
    U2["2. Remove NaN predictors"]
    U3["3. Remove outside-image trackers<br/>(>50% outside)"]
    U4["4. Associate detections ↔ trackers<br/>(association module)"]
    U5["5. Update matched trackers"]
    U6["6. Handle new tracks:<br/>• Early frames: confidence gate<br/>• Later: 3-frame verification"]
    U7["7. Remove dead tracklets<br/>(time_since_update > max_age + age/10)"]
    U8["8. Return matched + unmatched + unmatched_gt"]

    U1 --> U2 --> U3 --> U4 --> U5 --> U6 --> U7 --> U8
```

---

### 3.3 Association Module (`libs/association.py`)

**Role:** Data association — assigns detections to existing trackers using cost matrices and the Hungarian algorithm.

**Functions:**

| Function                             | Description                                                                                                          |
|--------------------------------------|----------------------------------------------------------------------------------------------------------------------|
| `associate_detections_to_trackers()` | Main assignment: IOU matrix → Hungarian → filter low IOU → extended matching for occluded → occlusion classification |
| `find_new_trackers()`                | (Deprecated) Simple 2-frame IOU matching                                                                             |
| `find_new_trackers_2()`              | 3-frame IOU chain matching to confirm new tracks                                                                     |

**Association Algorithm Flow:**

```mermaid
flowchart TD
    A1["Compute IOU matrix<br/>dets × trackers"]
    A2["Hungarian assignment<br/>(maximize IOU)"]
    A3["Filter matches:<br/>IOU < 0.3 → unmatched"]
    A4{"Unmatched detections<br/>&& unmatched trackers<br/>&& history exists?"}
    A5["Extended matching:<br/>unmatched dets ↔ unmatched_before<br/>+ extended IOU on unmatched trackers"]
    A6["Merge extended matches<br/>into primary matches"]
    A7["Classify unmatched trackers:<br/>• IOs occlusion check<br/>• Confidence scoring<br/>→ occluded vs truly lost"]

    A1 --> A2 --> A3 --> A4
    A4 -->|Yes| A5 --> A6 --> A7
    A4 -->|No| A7
```

**Occlusion Classification Logic (lines 117-132):**

```mermaid
flowchart LR
    O1["Unmatched Tracker"] --> O2["Compute IOs (Intersection over Self)<br/>max overlap with all other trackers"]
    O2 --> O3{"IOs > 0.3<br/>&& confidence > conf_trgt?"}
    O3 -->|Yes| O4["→ OCCLUDED<br/>(keep prediction)"]
    O3 -->|No| O5{"confidence > conf_objt?"}
    O5 -->|Yes| O4
    O5 -->|No| O6["→ TRULY UNMATCHED<br/>(lost)"]
```

---

### 3.4 Cost Calculation (`libs/calculate_cost.py`)

**Role:** Computes all cost/similarity metrics used in data association.

**Functions:**

| Function                                    | Description                                        |
|---------------------------------------------|----------------------------------------------------|
| `iou(bb_det, bb_trk)`                       | Standard Intersection over Union (JIT-compiled)    |
| `iou_ext(bb_det, bb_trk, ext)`              | IOU with uniform box extension factor              |
| `iou_ext_sep(bb_det, bb_trk, ext_w, ext_h)` | IOU with separate width/height extension           |
| `outside(trk, img_s)`                       | Fraction of tracker outside image boundaries       |
| `area_cost(bb_det, bb_trk)`                 | Width & height ratio similarity cost               |
| `cal_iou(dets, trks)`                       | Full IOU matrix between two sets of boxes          |
| `cal_ios_matrix(trks)`                      | Intersection over Self matrix (self-overlap)       |
| `cal_iou_gt(dets, trks)`                    | IOU matrix with separate detection vs tracker sets |
| `cal_outside(trks, scene)`                  | Outside-image ratio for all trackers               |
| `iou_batch(bb_det, bb_trk_list)`            | Batch IOU of one detection against many trackers   |

**Extended IOU Concept:**

The extension factor grows with occlusion duration:

- `ext_w = min(1.2, (time_since_observed + 1) × 0.3)`
- `ext_h = min(0.5, (time_since_observed + 1) × 0.1)`

This widens the search region around occluded trackers, making it easier to re-associate them when they reappear.

---

### 3.5 Kalman Filter Tracker (`libs/kalman_tracker.py`)

**Role:** Per-object state estimation using a constant-velocity Kalman filter.

**Class: `KalmanBoxTracker`**

**State Vector (7-dimensional):**

```
x = [u, v, s, r, u_dot, v_dot, s_dot]
```

Where:

- `u, v` — bounding box center coordinates
- `s` — area (width × height)
- `r` — aspect ratio (w/h) — **assumed constant**
- `u_dot, v_dot, s_dot` — velocities for position and area

**Observation Vector (4-dimensional):**

```
z = [u, v, s, r]
```

**Initialization Modes:**

| Mode            | When Used                              | Initial State                                               |
|-----------------|----------------------------------------|-------------------------------------------------------------|
| `init_mode = 0` | Early frames (first `min_hits` frames) | State from single detection, high velocity uncertainty      |
| `init_mode = 1` | 3-frame verified detections            | State from current det + velocity from (current - previous) |

```mermaid
flowchart TD
    K1["Kalman Predict<br/>x_k|k-1 = F · x_k-1|k-1"]
    K2{"Has<br/>observation?"}
    K3["Update with detection<br/>x_k|k = x_k|k-1 + K · (z - H · x_k|k-1)"]
    K4["Update without detection<br/>(occluded)<br/>+ reduce area velocity"]
    
    K1 --> K2
    K2 -->|Yes, isz=1| K3
    K2 -->|No, isz=0| K4
```

**Dynamic Aging:**

- `age` increments every frame (via predict)
- `time_since_update` increments every frame without an update
- `time_since_observed` increments when classified as occluded
- Tracker is removed when: `time_since_update > min(7, max_age + age/10)`
    - Note: older trackers get longer grace periods

---

### 3.6 Coordinate Conversion (`libs/convert.py`)

**Role:** Transforms between bounding box representations.

| Function          | Transformation                | Formula                                        |
|-------------------|-------------------------------|------------------------------------------------|
| `bbox_to_z(bbox)` | `[x1,y1,x2,y2]` → `[u,v,s,r]` | `u = x1 + w/2, v = y1 + h/2, s = w×h, r = w/h` |
| `x_to_bbox(x)`    | `[u,v,s,r]` → `[x1,y1,x2,y2]` | `w = √(s×r), h = s/w, x1 = u - w/2, ...`       |

---

### 3.7 Visualization (`libs/visualization.py`)

**Role:** Renders tracking results onto video frames for visual inspection.

**Key Components:**

| Component           | Description                                                                                                |
|---------------------|------------------------------------------------------------------------------------------------------------|
| `DisplayState`      | Static class with boolean flags controlling visibility of each element                                     |
| `dispaly_details()` | Renders frame with bounding boxes (trackers, unmatched, extended search regions, detections, ground truth) |
| `generate_video()`  | Compiles rendered frames into an AVI video                                                                 |

**Displayable Elements:**

- Active trackers (solid rectangle, color-coded by ID)
- Unmatched trackers (dashed rectangle)
- Extended search regions for occluded trackers (dashed, larger)
- Detections (black rectangle)
- Ground truth (red dashed)
- Track IDs (text overlay)
- Detection confidence scores (text overlay)

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class Sort_OH {
        +int max_age
        +int min_hits
        +list trackers
        +list area_avg_array
        +int frame_count
        +list unmatched
        +list unmatched_before
        +list unmatched_before_before
        +str seq
        +float conf_trgt
        +float conf_objt
        +update(dets, gts) tuple
    }

    class KalmanBoxTracker {
        +int count
        +KalmanFilter kf
        +int time_since_update
        +int id
        +int age
        +int time_since_observed
        +float confidence
        +__init__(bbox, init_mode, bbox_before)
        +update(bbox, isz) void
        +predict() ndarray
        +get_state() ndarray
    }

    class KalmanFilter {
        +ndarray F
        +ndarray H
        +ndarray P
        +ndarray Q
        +ndarray R
        +ndarray x
        +predict() void
        +update(z) void
    }

    Sort_OH "1" --> "*" KalmanBoxTracker : manages
    KalmanBoxTracker "1" --> "1" KalmanFilter : uses

    class convert {
        +bbox_to_z(bbox) ndarray
        +x_to_bbox(x, score) ndarray
    }

    class calculate_cost {
        +iou(bb_det, bb_trk) float
        +iou_ext(bb_det, bb_trk, ext) float
        +iou_ext_sep(bb_det, bb_trk, ext_w, ext_h) float
        +outside(trk, img_s) float
        +area_cost(bb_det, bb_trk) float
        +cal_iou(dets, trks) ndarray
        +cal_ios_matrix(trks) ndarray
        +cal_outside(trks, scene) ndarray
        +iou_batch(bb_det, bb_trk_list) ndarray
    }

    class association {
        +associate_detections_to_trackers(mot_tracker, detections, trackers, groundtruths, average_area) tuple
        +find_new_trackers(detections, detections_before) ndarray
        +find_new_trackers_2(detections, detections_before, detections_before_before, average_area) tuple
    }

    Sort_OH --> association : calls
    association --> calculate_cost : computes matrices
    KalmanBoxTracker --> convert : format conversion

    class DisplayState {
        +bool display
        +bool display_trgts
        +bool display_unmatched_trks
        +bool display_extended
        +bool display_dets
        +bool display_gt
        +bool display_gt_diff
        +bool display_trgt_id
        +bool display_det_uncer
    }

    class visualization {
        +dispaly_details(common_path, imgFolder, frame, dets, gts, trackers, unmatched_trckr, unmatched_gts, mot_trackers) void
        +generate_video(image_folder, video_name, fps) void
    }

    tracker_app --> Sort_OH : instantiates
    tracker_app --> visualization : calls
```

---

## 5. Data Flow Diagram

```mermaid
flowchart TD
    subgraph "Input Data"
        DET["det.txt<br/>YOLOX detections<br/>[frame, id, x, y, w, h, conf]"]
        GT["gt/gt.txt<br/>Ground Truth<br/>[frame, id, x, y, w, h, ...]"]
    end

    subgraph "tracker_app.py Processing Loop"
        LOAD["Load per-frame<br/>detections & GT"]
        FILTER["Filter dets<br/>(conf < 0.3)"]
        CONV["Convert bbox<br/>(x,y,w,h)→(x1,y1,x2,y2)"]
        CALL["Sort_OH.update(dets, gts)"]
        WRITE["Write MOT results<br/>frame,id,x,y,w,h,1,-1,-1,-1"]
        VIS["Visualization.display_details()"]
    end

    subgraph "Sort_OH.update() Processing"
        PREDICT["Kalman predict<br/>all trackers"]
        CLEAN["Remove NaN &<br/>outside-image trackers"]
        ASSOC["associate_detections<br/>_to_trackers()"]
        MATCH_UPDATE["Update matched trackers<br/>with detections"]
        OCCL_UPDATE["Update occluded trackers<br/>with predictions"]
        NEW_TRK["Create new trackers:<br/>• Early: conf > 0.6<br/>• Later: 3-frame verification"]
        DEATH["Remove dead tracklets"]
    end

    subgraph "Association Sub-Process"
        IOU_MAT["Compute IOU matrix<br/>dets × trks"]
        HUNGARIAN["Hungarian algorithm<br/>(max sum IOU)"]
        FILTER_IOU["Remove matches<br/>with IOU < 0.3"]
        EXT_MATCH["Extended matching<br/>unmatched dets ↔ history<br/>+ extended IOU"]
        OCCL_CLASS["Classify unmatched<br/>as occluded or lost"]
    end

    subgraph "Output Data"
        RESULT["output_*.txt<br/>MOT format"]
        IMAGES["img/*.jpg<br/>Visualized frames"]
        VIDEO["Video_*.avi<br/>Optional video"]
    end

    DET --> LOAD
    GT --> LOAD
    LOAD --> FILTER --> CONV --> CALL
    CALL --> PREDICT --> CLEAN --> ASSOC
    ASSOC --> IOU_MAT --> HUNGARIAN --> FILTER_IOU --> EXT_MATCH --> OCCL_CLASS
    OCCL_CLASS --> MATCH_UPDATE
    OCCL_CLASS --> OCCL_UPDATE
    OCCL_CLASS --> NEW_TRK --> DEATH
    CALL --> WRITE
    CALL --> VIS
    WRITE --> RESULT
    VIS --> IMAGES --> VIDEO
```

---

## 6. Per-Frame Processing Sequence

```mermaid
sequenceDiagram
    participant App as tracker_app.py
    participant SOH as Sort_OH
    participant Assoc as association.py
    participant Cost as calculate_cost.py
    participant KF as KalmanBoxTracker
    participant Vis as visualization.py

    Note over App: For each frame in sequence
    App->>App: Load frame detections & GT
    App->>App: Filter low-confidence dets
    App->>App: Convert bbox format
    
    App->>SOH: update(dets, gts)
    
    SOH->>KF: predict()
    KF-->>SOH: predicted positions
    
    SOH->>SOH: Remove invalid trackers
    
    SOH->>Assoc: associate_detections_to_trackers(self, dets, trks, gts, avg_area)
    
    Assoc->>Cost: cal_iou(dets, trks)
    Cost-->>Assoc: IOU matrix
    
    Assoc->>Assoc: Hungarian assignment
    
    Assoc->>Cost: cal_ios_matrix(trks)
    Cost-->>Assoc: IOS matrix (self-overlap)
    
    Assoc->>Assoc: Extended matching for occluded
    Assoc->>Assoc: Classify unmatched trackers
    
    Assoc-->>SOH: matches, unmatched_dets, unmatched_trks, occluded_trks, unmatched_gts
    
    SOH->>KF: update(detection, 1) [matched]
    SOH->>KF: update(prediction, 0) [occluded]
    
    SOH->>Assoc: find_new_trackers_2() [3-frame verification]
    Assoc-->>SOH: confirmed new track indices
    
    SOH->>SOH: Create new KalmanBoxTrackers
    SOH->>SOH: Remove dead tracklets
    
    SOH-->>App: tracked_objects, unmatched_trks, unmatched_gts
    
    App->>App: Write MOT output file
    App->>Vis: display_details(frame data)
```

---

## 7. Tracker Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> Unconfirmed : Detection appears<br/>(first min_hits frames)
    
    Unconfirmed --> Unconfirmed : Not matched<br/>→ stays unconfirmed
    Unconfirmed --> Active : Matched + conf > 0.6
    
    Active --> Active : Matched to detection<br/>→ normal update
    Active --> Occluded : Unmatched + IOs > 0.3<br/>+ confidence > conf_trgt(0.35)
    Active --> Occluded : Unmatched + confidence > conf_objt(0.75)
    Active --> Lost : Unmatched + fails occlusion criteria
    
    Occluded --> Active : Re-matched via extended IOU
    Occluded --> Occluded : Still unmatched<br/>→ confidence degrades
    Occluded --> Lost : confidence drops<br/>or time_since_update > threshold
    
    Lost --> [*] : Removed from tracker list
```

**Tracker Death Condition:**

```
time_since_update > min(7, max_age + age/10)
```

This formula gives older trackers a longer grace period before being considered dead.

---

## 8. Occlusion Handling

The occlusion handling system is the core contribution of this project over baseline SORT.

### 8.1 Detection Flow

```mermaid
flowchart TD
    IN["Unmatched Tracker"]
    
    subgraph "Occlusion Classification"
        C1["Increment time_since_observed"]
        C2["Compute tracker area"]
        C3["Compute confidence =<br/>min(1, age / (tso × 10) × (area / avg_area))"]
        C4{"IOs (max self-overlap<br/>with other trackers) > 0.3?"}
        C5{"confidence > conf_trgt<br/>(0.35)?"}
        C6{"confidence > conf_objt<br/>(0.75)?"}
    end
    
    subgraph "Outcomes"
        OCC["→ OCCLUDED<br/>• Extend search region<br/>• Predict-only update<br/>• Keep for re-match"]
        LOST["→ LOST<br/>• No further tracking<br/>• Will be removed"]
    end

    IN --> C1 --> C2 --> C3 --> C4
    C4 -->|Yes| C5
    C5 -->|Yes| OCC
    C5 -->|No| LOST
    C4 -->|No| C6
    C6 -->|Yes| OCC
    C6 -->|No| LOST
```

### 8.2 Extended Search Region

When a tracker is occluded and needs to be re-matched, the search region grows:

```
ext_w = min(1.2, (time_since_observed + 1) × 0.3)  → width expansion
ext_h = min(0.5, (time_since_observed + 1) × 0.1)   → height expansion
```

The extended IOU is computed as:

```
SearchRegion = [
    x1 - w × ext_w / 2,
    y1 - h × ext_h / 2,
    x2 + w × ext_w / 2,
    y2 + h × ext_h / 2
]
```

The asymmetry (ext_w > ext_h) reflects that objects tend to move more horizontally (walking) than vertically in
surveillance footage.

---

## 9. Cost Matrix Computation

The association uses multiple cost metrics:

```mermaid
flowchart TD
    subgraph "Primary Association (standard IOU)"
        P1["IOU Matrix<br/>dets × trackers<br/>size: N_dets × N_trks"]
        P2["Hungarian Assignment<br/>(maximize sum IOU)"]
        P3["Filter: IOU > 0.3"]
    end

    subgraph "Extended Association (occluded re-match)"
        E1["Extended IOU Matrix<br/>unmatched_dets × unmatched_trks<br/>separate w/h extension"]
        E2["Hungarian Assignment"]
        E3["Filter: extended IOU > 0.3<br/>+ IOU(det, unmatched_before) > 0.3"]
    end

    subgraph "New Tracker Verification (3-frame)"
        N1["IOU(dets, dets_before)"]
        N2["IOU(dets_before, dets_before_before)"]
        N3["Chain: det ↔ det_before ↔ det_before_before<br/>both IOU > 0.3"]
    end

    subgraph "Occlusion Detection"
        O1["IOS Matrix<br/>trks × trks (self-overlap)"]
        O2["Max IOS per tracker<br/>→ occlusion score"]
    end

    P1 --> P2 --> P3
    E1 --> E2 --> E3
    N1 --> N3
    N2 --> N3
    O1 --> O2
```

---

## 10. Kalman Filter Details

### 10.1 State Transition Model

```mermaid
flowchart LR
    subgraph "State Vector (7D)"
        X1["u: center x"]
        X2["v: center y"]
        X3["s: area"]
        X4["r: aspect ratio (const)"]
        X5["u_dot: velocity x"]
        X6["v_dot: velocity y"]
        X7["s_dot: area change rate"]
    end

    subgraph "Observation Vector (4D)"
        Z1["u: center x"]
        Z2["v: center y"]
        Z3["s: area"]
        Z4["r: aspect ratio"]
    end

    X1, X2, X3, X4, X5, X6, X7 --> F["State Transition Matrix F"]
    F --> X1_t1["u_next = u + u_dot"]
    F --> X2_t1["v_next = v + v_dot"]
    F --> X3_t1["s_next = s + s_dot"]
    F --> X4_t1["r_next = r"]
    F --> X5_t1["u_dot_next = u_dot"]
    F --> X6_t1["v_dot_next = v_dot"]
    F --> X7_t1["s_dot_next = s_dot"]
```

**Transition Matrix F:**

```
F = [[1, 0, 0, 0, 1, 0, 0],
     [0, 1, 0, 0, 0, 1, 0],
     [0, 0, 1, 0, 0, 0, 1],
     [0, 0, 0, 1, 0, 0, 0],   ← aspect ratio is constant
     [0, 0, 0, 0, 1, 0, 0],
     [0, 0, 0, 0, 0, 1, 0],
     [0, 0, 0, 0, 0, 0, 1]]
```

### 10.2 Kalman Filter Update Modes

```mermaid
flowchart TD
    subgraph "isz = 1: Full Update (matched detection)"
        FU1["Receive detection bbox z"]
        FU2["Compute innovation: y = z - H·x"]
        FU3["Compute Kalman gain: K = P·H^T·(H·P·H^T + R)⁻¹"]
        FU4["Update state: x = x + K·y"]
        FU5["Update covariance: P = (I - K·H)·P"]
        FU6["Reset time_since_observed = 0"]
    end

    subgraph "isz = 0: Prediction Only (occluded)"
        PO1["Reduce area velocity: x[6] /= 2"]
        PO2["Kalman update with z = None"]
        PO3["State evolves via predict only"]
    end

    FU1 --> FU2 --> FU3 --> FU4 --> FU5 --> FU6
    PO1 --> PO2 --> PO3
```

The velocity damping (reducing `s_dot` by half each occluded frame) prevents the area estimate from growing unboundedly
during prolonged occlusion.

---

## 11. New Tracker Discovery (3-Frame Verification)

To reduce false-positive tracks from noisy detections, new trackers are only created after the same object appears
consistently across 3 consecutive frames.

```mermaid
flowchart TD
    subgraph "Frame N-2"
        F1["unmatched_before_before<br/>dets at frame N-2"]
    end

    subgraph "Frame N-1"
        F2["unmatched_before<br/>dets at frame N-1"]
    end

    subgraph "Frame N"
        F3["unmatched<br/>dets at frame N"]
    end

    F1 -->|"IOU > 0.3"| F2
    F2 -->|"IOU > 0.3"| F3
    F3 -->|"!"| NEW["New Tracker Created<br/>if sum_confidence > 2.0"]
```

**Conditions for new tracker:**

1. Detection appears in 3 consecutive frames
2. IOU > 0.3 between consecutive frame pairs
3. Sum of detection confidences across 3 frames > 2.0
4. Frame count > `min_hits` (initial bootstrap phase uses simpler confidence gate)

---

## 12. Matching Strategy

The complete matching strategy has two layers:

### Layer 1: Primary Assignment

1. Compute IOU matrix: `N_dets × N_trks`
2. Apply Hungarian algorithm to maximize total IOU
3. Filter pairs with IOU < 0.3 → move to unmatched

### Layer 2: Extended Occlusion Matching

Applied when all three conditions are met:

- There are unmatched detections
- There are unmatched trackers
- `unmatched_before` history is non-empty

1. Compute IOU between unmatched detections and `unmatched_before` history
2. Compute extended IOU between unmatched detections and unmatched trackers
3. Hungarian assignment on extended IOU matrix
4. Accept match only if:
    - Extended IOU > 0.3
    - IOU(det, history) > 0.3 (detection is consistently present)
5. Remove matched items from unmatched lists

---

## 13. Output Format

Results are written in the **MOT challenge format**:

```
frame, id, x, y, w, h, conf, -1, -1, -1
```

| Field        | Description                                        |
|--------------|----------------------------------------------------|
| `frame`      | 1-based frame number                               |
| `id`         | Track ID (1-based, 0 → KalmanBoxTracker.count + 1) |
| `x, y`       | Top-left corner of bounding box                    |
| `w, h`       | Width and height of bounding box                   |
| `conf`       | Always 1 (tracked with certainty)                  |
| `-1, -1, -1` | Placeholder fields (not used)                      |

---

## 14. Dependencies and Configuration

### Dependencies

| Package         | Purpose                                       |
|-----------------|-----------------------------------------------|
| `numpy`         | Numerical computations, array operations      |
| `scipy`         | Hungarian algorithm (`linear_sum_assignment`) |
| `filterpy`      | Kalman Filter implementation                  |
| `numba`         | JIT compilation for IOU computation           |
| `matplotlib`    | Visualization, image rendering                |
| `PIL/Pillow`    | Image loading                                 |
| `opencv-python` | Video generation                              |
| `tqdm`          | Progress bars                                 |

### Key Configuration Parameters

| Parameter        | Location         | Default | Description                                |
|------------------|------------------|---------|--------------------------------------------|
| `max_age`        | `tracker.py`     | 3       | Max frames before untracked object is lost |
| `min_hits`       | `tracker.py`     | 3       | Frames before 3-verification kicks in      |
| `conf_trgt`      | `tracker_app.py` | 0.35    | Confidence threshold for occluded targets  |
| `conf_objt`      | `tracker_app.py` | 0.75    | Confidence threshold for objects           |
| `iou_threshold`  | `association.py` | 0.3     | Minimum IOU for valid match                |
| Detection filter | `tracker_app.py` | 0.3     | Minimum detection confidence               |
| New tracker sum  | `tracker.py`     | 2.0     | Sum of 3-frame confidences for new track   |

---

## 15. Future Work

- **Real-time video input**: Add support for live camera streams instead of pre-recorded sequences
- **Deep appearance features**: Integrate ReID embeddings to complement IOU-based matching (e.g., DeepSORT-style)
- **Adaptive thresholds**: Dynamically adjust occlusion parameters based on scene statistics
- **Multi-class tracking**: Extend to track different object categories simultaneously
- **ID management**: Reduce identity switches during long occlusions
- **Performance optimization**: GPU acceleration for matrix operations
- **Interactive GUI**: Real-time visualization with parameter tuning
- **Online learning**: Update appearance models during tracking

---

## 16. References

1. Bewley, A., Ge, Z., Ott, L., Ramos, F., & Upcroft, B. (2016). *Simple Online and Realtime Tracking*. arXiv:
   1602.00763.
2. Milan, A., Leal-Taixé, L., Reid, I., Roth, S., & Schindler, K. (2016). *MOT16: A Benchmark for Multi-Object
   Tracking*. arXiv:1603.00831.
3. Ge, Z., Liu, S., Wang, F., Li, Z., & Sun, J. (2021). *YOLOX: Exceeding YOLO Series in 2021*. arXiv:2107.08430.
4. Wojke, N., Bewley, A., & Paulus, D. (2017). *Simple Online and Realtime Tracking with a Deep Association Metric*.
   arXiv:1703.07402.
5. Labbe, R. *FilterPy* library documentation. https://github.com/rlabbe/filterpy
6. MOT17 Challenge Dataset. https://motchallenge.net/