### 1. Why patches instead of pixels
- Transformers- takes in a list of vectors one per word, and lets each word look at others. 
- But an image is a grid of pixels eg: 224px X 224px X 3 color values
2020 Google An Image is Worth 16x16 words : cuts the image into small patches, turn each to a vector, push it to a transformer and get the label eg:cat.
- Attention compares every token with every other token, so its cost grows with the **square** of the sequence length.
- One pixel per token: 224×224 = 50,176 tokens → ~2.5 billion attention scores per head per layer.
- 16×16 patches: 14×14 grid = **196 tokens** → only ~38,416 scores.
- Each patch holds 256 pixels, so the sequence is 256× shorter and attention work drops by 256² ≈ **65,536×**.
- Patch size is a trade-off (the paper also tries 14 and 32): smaller patches see more detail but cost much more compute.

### 2. Turning a patch into a vector (patch embedding)
- 14x14 grid = 196 patches
- A 16×16×3 patch is flattened into **768 numbers**.
- It's multiplied by a learned matrix **E** (768xD) to get a vector of size D (768 for ViT-Base model).
- The **same E is shared across all 196 patches**, so an identical patch gets the same vector wherever it sits.
- This is the same as a **convolution with kernel size = stride = 16**.
- The learned filters look like stripes and color blobs ("basis functions" for fine detail).

### 3. The "bag of patches" problem → position embeddings
- finally we get 196 vectors
- Attention only looks at patch content, so shuffling patches gives the same outputs, just reordered. Without position info the model **can't tell a cat from a scrambled cat**.
![alt text](images/image-1.png)
- Fix: add a **learned position vector** per slot (same size as a patch vector), numbered in reading order (left→right, top→bottom).
- The model is never told the 2D layout, and these vectors start as random noise.

### 4. The model learns the grid on its own
- After training, nearby slots have similar position vectors, and slots in the same row or column are similar too, so the 2D grid shows up without being given.
- Few-shot linear probe results (ViT-Base, 5 ImageNet images per class):
  - 1D learned positions: **64.2%**
  - 2D (row + column) positions: **64.0%**
  - No positions: **61.4%**
- Takeaway: most of what makes a cat a cat is **inside the patches**; position helps, but only a little.
![alt text](images/image.png)

### 5. The class token ([CLS])
![alt text](images/image-2.png)
- Borrowed from **BERT**: an extra learned token with no pixels is put in front of the patches, so the sequence is **197** long. It gets position slot 0.
- It attends to all patches in every layer and gathers information from the whole image.
- At the end a small head turns it into class scores.
- Alternative: average all patch outputs (like ResNet's global pooling). This works about as well with a lower learning rate.
![alt text](images/image-3.png)

### 6. Inside one encoder layer
- **LayerNorm → Multi-Head Self-Attention → residual add**
- **LayerNorm → MLP (2 layers, GELU between) → residual add**, applied to each token separately.
![alt text](images/image-4.png)

- Attention per head:
  - Each token gets a **query**, **key** and **value**.
  - The query is dot-producted with all 197 keys and divided by √(key size).
  - Softmax turns the scores into weights that sum to 1.
  ![alt text](images/image-5.png)

  - Scaling matters because large dot products make softmax put almost all weight on one token, which makes the gradients vanish.
  ![alt text](images/image-6.png)

  - The new token vector is the weighted average of the values.
  ![alt text](images/image-7.png)

- ViT-Base: **12 heads × 12 layers**.

### 7. Full forward pass
![alt text](images/image-8.png)
1. 224×224 image → 196 patches × 768 numbers
2. Shared matrix E → 196 embedding vectors
3. Put the [CLS] token in front and add position embeddings → 197 × 768
4. Pass through 12 encoder layers (the shape stays **197 × 768** throughout)
5. Take the [CLS] output → LayerNorm → classification head → "cat"
(head gives score for each class, biggest one says cat)
- ViT-Base has ~**86M parameters**. Apart from the patch cutting, **nothing in it is designed for images**.

### 8. Global view from layer one (vs CNN)
![alt text](images/image-9.png)
- A CNN's 3×3 kernel only mixes immediate neighbours, so its receptive field grows slowly with depth.
- In ViT **any patch can attend to any other patch from the first layer**.

![alt text](images/image-10.png)

- Measured attention distance:
  - Early layers have both **global heads** and **local heads** (the local ones likely act like early conv layers).
  - Attention distance grows in deeper layers.
- ViT *can* look locally, but it has to **discver/learn** to from data.

### 9. The price: data hunger
- CNNs have **built-in inductive biases**: locality and translation equivariance. ViT has to learn these from examples.
- On **ImageNet alone (~1.3M images)**: ResNets of similar size win, and ViT-Large even scores below ViT-Base.
- On subsets of **JFT** (Google internal dataset), comparing ViT-B/32 with ResNet-50:
  - At 9M images, ViT is much worse.
  - From 90M images up, ViT is better.
- Pre-trained on all **300M JFT images**, ViT-Huge reaches **88.55% top-1** on ImageNet.
![alt text](images/image-11.png)

### Key takeaway
- ViT trades CNN's hard-coded assumptions for the freedom to learn its own, and **with enough data that pays off**.
- On small datasets, use a **CNN** or a **pre-trained ViT**.