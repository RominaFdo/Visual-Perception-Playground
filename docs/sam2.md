## SAM 2: Segement Anything in Images and Videos
### 1. What SAM 2 is
- Meta's follow-up to Segment Anything (SAM), extending it from images to **videos**.
- Task: **Promptable Visual Segmentation (PVS)**. You click on an object in one frame, and the model segments and tracks it through the whole video.
- Prompts can be **clicks, boxes or masks**. If the model loses the object, you can correct it by prompting other frames.

### 2. Architecture
![alt text](images/image-12.png)
- Essentially **SAM plus a memory mechanism**.
- It processes video **frame by frame (streaming)**, so the whole video is never loaded into memory.
- Each frame goes through a **Hiera image encoder** (a hierarchical vision transformer).
- A **memory attention module** conditions the current frame on memories of earlier frames.
![alt text](images/image-13.png)
- Memory has three parts:
  - A **FIFO queue** of recent frames (~last 6).
  - Memories of **prompted frames**, which are more important because they hold the user's ground truth.
  - **Object pointers**: lightweight vectors holding high-level semantic information about the object.
- **Ambiguity** (for example, clicking a tire: tire or whole car?): the model outputs multiple masks and propagates the **highest-confidence** one.
  - The presenter is skeptical that this could behave oddly in practice, and notes the paper barely discusses failure cases.

### 3. SA-V dataset
- Built with a **human-in-the-loop data engine** in three phases, each time putting the improved model back in to speed up annotators.
- The claim is the **largest video segmentation dataset**: **35.5M masks across 50.9K videos**.

### 4. Results
- Caveat: some comparisons (XMem++, Cutie) are against **semi-supervised VOS** methods that need a full mask on frame 1, while SAM 2 works from just clicks. So it's "not apples to apples".
- On like-for-like tasks, SAM 2 still wins, often by a large margin.
- **Zero-shot** on 9 video datasets, it beats baselines that combine SAM with video trackers.
- It needs about **3× fewer interactions** than previous approaches.
- On images it is **6× faster than SAM** with similar or better accuracy.
![alt text](images/image-14.png)

### 5. Positives
- Releases **model, dataset and training code**, which is proper open science.
- **Real-time**: ~**43.8 FPS** for the B+ model, so it's usable interactively.

### 6. Limitations
- Struggles with **thin structures, fast-moving objects, and crowded scenes** with similar nearby objects.
- Multiple objects are **tracked independently**, with no communication between tracks (a missed opportunity).
- Memory is limited: only recent and prompted frames, stored as spatial feature maps. This may lose **temporal patterns** useful for occlusions and appearance changes.
![alt text](images/image-15.png)

### 7. Verdict
- A **solid incremental improvement**, not a revolution: the streaming architecture with memory is elegant, and the data effort is impressive.
- The real test is how well it generalizes to **hard real-world videos**, not just benchmarks.