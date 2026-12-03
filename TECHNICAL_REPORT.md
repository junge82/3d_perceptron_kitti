# KITTI LiDAR-Camera Perception Pipeline: Implementation and Runtime Telemetry

## 1. Executive Summary
This report describes the current ROS 2 Jazzy perception pipeline and selected implementation changes recorded in the repository history. 
The system processes KITTI camera and LiDAR data through camera detection, LiDAR clustering, projected-center fusion, and bird's-eye-view (BEV) visualization.

---

## 2. Pipeline Architecture & Data Flow

The launch configuration plays a KITTI ROS 2 bag into camera and LiDAR branches. Fusion pairs the resulting detections by timestamp. The BEV visualizer caches the most recent fused detections and renders when a no-ground point cloud arrives.

```mermaid
flowchart LR
    bag[(KITTI ROS 2 bag)]

    subgraph camera_path[Camera branch]
        image["/kitti/camera_left/image_raw"]
        detector["camera_detector_node<br/>resize · ONNX inference · NMS"]
        detections2d["/detection/camera_2d"]
        annotated["/detection/camera_annotated"]
        image --> detector
        detector --> detections2d
        detector --> annotated
    end

    subgraph lidar_path[LiDAR branch]
        cloud["/kitti/velodyne/pointcloud"]
        preprocess["PointCloud2 view · ROI filter"]
        voxel["Voxel downsampling"]
        ransac["RANSAC ground removal"]
        capped["No-ground point limit · first 15,000"]
        noground["/lidar/points_no_ground"]
        dbscan["DBSCAN · cluster filtering"]
        clusters["/detection/lidar_clusters"]
        cloud --> preprocess --> voxel --> ransac --> capped --> dbscan
        dbscan --> clusters
        dbscan --> noground
    end

    bag --> image
    bag --> cloud

    detections2d --> fusion["frustum_fusion_node<br/>approximate-time sync · projection · association"]
    clusters --> fusion
    fusion --> fused["/detection/fused_3d"]

    subgraph bev_path[Asynchronous BEV visualization]
        cache["Latest fused detections"]
        trigger["Render on no-ground cloud"]
        bev["bev_visualizer_node"]
        imageout["/visualization/bev_image"]
        cache --> bev
        trigger --> bev --> imageout
    end

    fused --> cache
    noground --> trigger
```

The diagram shows the four-node data flow. Camera and LiDAR detections converge at fusion; BEV uses the latest fused detections and the incoming no-ground cloud without synchronizing those two inputs.



---

## 3. Node Behavior

### 3.1. Camera Detection
The `camera_detector_node` converts each incoming ROS image to a BGR array, resizes it to the `1248 x 384` network input dimension, converts it to RGB, rearranges it to an NCHW memory layout, and initializes a contiguous, normalized CPU tensor. The ONNX Runtime session is configured with the `CUDAExecutionProvider` followed by the `CPUExecutionProvider`; actual operator placement depends on provider support. During initialization, the node runs two zero-input warm-up inferences with explicit I/O binding to exercise the inference path before processing camera messages.

For each frame, the node binds its CPU input tensor, binds the output directly to CUDA VRAM, invokes `run_with_iobinding()`, and transfers the resulting outputs back to the CPU for NumPy decoding and OpenCV non-maximum suppression (NMS). This I/O binding explicitly optimizes input/output memory placement; it does not achieve a fully zero-copy pipeline across the entire image stream, nor does it guarantee that all intermediate model sub-operations execute on CUDA kernels. The inference benchmark timer encompasses binding configuration, execution latency, and output memory copying. In the latest three-run benchmark, the median of per-run inference means was **4.93 ms** and the median of per-run P95 values was **7.81 ms**. The total camera callback median of per-run means was **11.50 ms** and its median of per-run P95 values was **19.94 ms**.

The annotated debug image is generated directly from the resized frame matrix, meaning all 2D detections are drawn and published natively in the `1248 x 384` model-input coordinate space.

### 3.2. LiDAR Clustering
The `lidar_cluster_node` instantiates a zero-copy NumPy view over the incoming `sensor_msgs/msg/PointCloud2` message buffer, interpreting the first 12 bytes of each point payload as contiguous XYZ float32 values. This direct memory-mapping assumes a static input field layout and bypasses non-finite value filtering. A highly vectorized bitmask applies the configured spatial X/Y/Z region of interest (ROI). Open3D device context allocation explicitly selects `CUDA:0` when hardware acceleration is available, defaulting asynchronously to `CPU:0` otherwise.

The sequential downstream processing pipeline is strictly ordered as follows: spatial ROI filtering, voxel downsampling, RANSAC-based ground plane segmentation, index-based point limiting, and spatial DBSCAN clustering. The rigid 15,000-point hard limit is enforced on the no-ground point subset *immediately following* RANSAC segmentation by selecting the first valid point indices; it does not act as a spatial bounding cap immediately after voxel downsampling. Bounding box extents and geometric spatial filters are computed in NumPy prior to publishing the ROS 3D detection clusters.

In the latest three-run real-time evaluation matrix, the median of per-run means was **0.02 ms** for NumPy byte slicing, **20.73 ms** for GPU-accelerated CUDA DBSCAN, and **31.90 ms** for the total LiDAR callback. The median of per-run P95 values was **0.02 ms**, **31.13 ms**, and **46.05 ms**, respectively.

### 3.3. Frustum Fusion
The `frustum_fusion_node` handles temporal alignment between the camera and LiDAR detection streams using an `ApproximateTimeSynchronizer` configured with a queue size of 3 and a 30 ms pairing slop. PyTorch selects CUDA when available and otherwise uses the CPU. The node does not subscribe to TF; its projection uses the fixed KITTI calibration matrices instead, so changes to the TF tree do not update this projection.

The node reads 3D cluster centers from `/detection/lidar_clusters` and projects them into the camera image using the `T_LIDAR_TO_CAM` extrinsic and `K_KITTI` intrinsic matrices from [calibration.py](ros2_ws/src/kitti_r1_perception/kitti_r1_perception/calibration.py). Tensor operations run on the selected PyTorch device (CUDA when available, CPU otherwise). Centers with camera-frame depth at or below 0.1 m are rejected. The projection then retains points inside the configured padded image bounds (`PADDING_X = 200`, `PADDING_Y = 100`).

For association, the node calculates the 2D Euclidean distance between each retained projected LiDAR center and every camera detection center using PyTorch tensor broadcasting. Each LiDAR center is matched independently to its nearest camera center when the distance is below `match_radius` (default: 50 pixels); for centers within 10 m of the LiDAR origin, the node triples this radius. This is not a global one-to-one assignment. The `box_class_det` method can then adjust the camera class using LiDAR box dimensions and footprint heuristics. See [frustum_fusion_node.py](ros2_ws/src/kitti_r1_perception/kitti_r1_perception/frustum_fusion_node.py) for the implementation.

In the latest three-run evaluation at native 10 Hz playback, the median of per-run means was **2.54 ms** for Fusion Compute Interval and **3.38 ms** for Fusion Total Callback. The median of per-run P95 values was **5.34 ms** and **6.47 ms**, respectively. The median of per-run mean timestamp differences remained **1.15 ms**.

*Near-range dropout note:* A target may be absent from incoming LiDAR clusters, but this report does not establish the physical cause of such dropouts. Fusion cannot recover a cluster that was not detected upstream. The projection padding only broadens the image bounds used for association; it does not restore missing LiDAR points or guarantee re-association. Any attribution to vehicle geometry or the HDL-64E channel layout should be validated against raw point-cloud data.

### 3.4. BEV Visualization
The `bev_visualizer_node` caches the latest fused 3D detections and renders an updated Bird’s-Eye View (BEV) canvas whenever a valid no-ground point cloud arrives. This visualization node operates asynchronously; it does not strictly synchronize its inputs via message filters, nor does it cache raw camera images. Point data is parsed through a zero-copy NumPy view and rasterized onto a discrete pixel grid via flat index mapping. Range guides, ego-vehicle boundaries, and in-range fused 3D bounding boxes with exact yaw headings are drawn onto the matrix before publishing the `/visualization/bev_image` topic.

In the latest three-run evaluation, this asynchronous rendering method runs independently of upstream topic slop, with a median of per-run means of **2.76 ms** and a median of per-run P95 values of **5.32 ms** for the visual canvas callback. See [bev_visualizer_node.py](ros2_ws/src/kitti_r1_perception/kitti_r1_perception/bev_visualizer_node.py) for the rendering and callback implementation.

*Notes:* The displayed overlay FPS is the smoothed, low-pass filtered BEV render callback rate, not the end-to-end pipeline throughput. Because the fusion node conditionally publishes only non-empty detection arrays, a processing cycle with zero fused detections does not clear the active BEV memory pointer cache; the previous valid detection set remains visible until a new fused message overwrites the pointer.

## 4. Runtime Configuration

### 4.1. Environment and Playback
The following entries from `pixi.toml` describe the relevant runtime dependencies:
```toml
[system-requirements]
cuda = "12.9"
libc = "2.31"

[dependencies]
ros-jazzy-desktop = "*"
ros-jazzy-cv-bridge = ">=4.1.0,<5"
ros-jazzy-foxglove-bridge = "*"
numpy = "*"
opencv = ">=4.12.0,<5"
transforms3d = ">=0.4.2"

[target.linux-64.dependencies]
pytorch-gpu = ">=2.10.0,<2.11.0"
onnxruntime = ">=1.20.1"
cuda-version = "==12.9"
```

The launch file defaults to the `2011_09_29_drive_0071_sync` bag, simulation time, and a playback rate of `1.0`. The `pixi run run-pipeline` task launches the same file with an eight-second startup delay and captures console output in `pipeline_session.log`, overwriting the prior log.

### 4.2. Message Field Handling
The camera node writes 2D box centers using `bbox.center.position.x` and `.y`. Fusion accepts either that form or a center exposing direct `.x` and `.y` attributes. Camera class IDs and scores are stored under `ObjectHypothesisWithPose.hypothesis`; fusion and BEV also contain fallback handling for flat `class_id` and `score` fields. These statements describe the forms handled by this codebase.

## 5. Measurement Scope
The benchmark summary below covers three completed playback runs. Sample counts differ by metric. Per-run means and P95s are calculated from each run's samples; cross-run values are the medians of those per-run statistics. P99 remains in the raw benchmark output but is not used as the primary performance comparison because it emphasizes rare tail events. Pre-callback age is the node clock minus the message timestamp, not callback processing latency; it can be negative when simulated and message clocks are offset. The `GPU` and `CUDA` labels are retained from the telemetry, but the code can select CPU execution for Open3D and PyTorch, and ONNX Runtime is configured with both CUDA and CPU providers. Confirm the active device and provider when interpreting a run.


## 6. Reported Runtime Telemetry

The latest summary covers three 1.0x playback runs on a desktop equipped with an NVIDIA GeForce RTX 4060 GPU and an Intel Core i5-12400 CPU. Each playback took approximately 110.7 seconds. The benchmark's per-run values and cross-run aggregation are summarized below.

### 6.1. Runtime Log Snapshot (Single Frame Example)
The following illustrative live telemetry excerpt from an earlier runtime snapshot demonstrates a single-frame execution cycle, capturing the immediate delta between raw compute kernels and total ROS 2 callback wrappers. These individual values are not the latest three-run aggregates:

```text
[camera_detector_node-2] ONNX Inference: 5.01ms  | Pre-Callback Age: -5.28ms | Total Callback: 12.76ms
[lidar_cluster_node-1]   Numpy Slice: 0.02ms     | GPU DBSCAN Cost: 21.12ms  | Total Callback: 33.06ms
[frustum_fusion_node-3]  Parallel Matrix Broadcasting | GPU Processing: 2.74ms   | Total Callback: 3.51ms
[bev_visualizer_node-4]  Asynchronous BEV Render Complete. Pipeline Speed: 10.0 FPS | Canvas Cost: 2.59ms
```
*Note: The BEV `PIPELINE` FPS text is calculated from intervals between render callbacks; it is not an independently measured end-to-end pipeline throughput.*

### 6.2. Automated Three-Run Benchmark Matrix (Statistical Cross-Run Summary)
The controller executed the same `2011_09_29_drive_0071_sync` bag three times at native 1.0x playback frequency (10 Hz). Each value below is the median of the corresponding per-run statistic; the P95 ranges show the minimum and maximum of those run-level percentiles.

| Metric | Median of run means | Median of run P95s | Range of run P95s |
| :--- | ---: | ---: | :---: |
| LiDAR total callback | 31.90 ms | 46.05 ms | 46.03–48.70 ms |
| LiDAR DBSCAN | 20.73 ms | 31.13 ms | 30.79–31.98 ms |
| Camera ONNX inference | 4.93 ms | 7.81 ms | 7.70–7.92 ms |
| Camera total callback | 11.50 ms | 19.94 ms | 19.13–20.50 ms |
| Fusion compute interval | 2.54 ms | 5.34 ms | 4.45–5.34 ms |
| Fusion total callback | 3.38 ms | 6.47 ms | 6.27–6.79 ms |
| BEV render callback | 2.76 ms | 5.32 ms | 5.31–5.65 ms |

Raw logs, one-second resource samples, JSON metadata, and per-run summaries are linked from the [latest generated benchmark summary](benchmark_results/20261202_175751_212718/benchmark_summary.md).

📊 Structural Insights from the 1.0x Real-Time Update

• Median Run-Mean Latency Remains Broadly Consistent: Compared with the **2026-10-27** benchmark, the latest median of per-run means is similar overall. LiDAR timings are slightly higher, while camera, fusion, and BEV timings are essentially unchanged; these separate three-run measurements do not indicate a material pipeline slowdown.


## References

- [LiDAR cluster node](ros2_ws/src/kitti_r1_perception/kitti_r1_perception/lidar_cluster_node.py)
- [Camera detector node](ros2_ws/src/kitti_r1_perception/kitti_r1_perception/camera_detector_node.py)
- [Frustum fusion node](ros2_ws/src/kitti_r1_perception/kitti_r1_perception/frustum_fusion_node.py)
- [BEV visualizer node](ros2_ws/src/kitti_r1_perception/kitti_r1_perception/bev_visualizer_node.py)
- [Playback launch configuration](ros2_ws/src/kitti_r1_perception/launch/myperception.launch.py)
- [Pixi environment and run task](pixi.toml)
- [Telemetry summary script](compute_pipeline_telemetry.py)
- [Benchmark protocol action plan](benchmark_action_plan.md)
