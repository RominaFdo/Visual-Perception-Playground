## GROUNDING DINO

### 1. Closed-set vs open-set detection
- **Closed-set**: detects only a predetermined set of known classes (e.g. the MS COCO classes such as bench and person).
- **Open-set**: also detects and categorizes **unseen/novel** objects (e.g. lions, the World Cup trophy) as the model's text understanding improves.
- Most advanced stage: **referring-style detection** of very specific objects (e.g. "the left lion", "the button man with his head up").
- Application: combine with **Stable Diffusion** to replace a detected object (e.g. swap the left lion for a dog).
![alt text](images/image-16.png)

### 2. Architecture
- **Input**: an image plus a text query describing what to find.
- **Backbones**: a **text backbone** (BERT) for text features and an **image backbone** (Swin Transformer) for visual features.
![alt text](images/image-17.png)

### 3. Feature enhancer (cross-modality fusion)
- Starts with **self-attention** on the text and image features separately, for more expressivity.
- **Image-to-text cross-attention**: queries come from the image, keys and values from the text. The model learns which parts of the text matter for each visual feature.
- **Text-to-image cross-attention**: the reverse. It learns which parts of the image matter for each text query.
- Ends with a **feed-forward layer** that produces the output.
![alt text](images/image-18.png)

### 4. Language-guided query selection
![alt text](images/image-19.png)
- Picks the **image features most relevant to the text query**.
- Inputs: image features, text features, and the number of queries to select.
![alt text](images/image-20.png)
![alt text](images/image-21.png)
- Steps:
  1. Compute the dot product between image and text features across the last dimension, giving a matrix with one row per image token and one column per text token.
  2. Take the **top-k highest values** across the image dimension.

### 5. Cross-modality decoder
![alt text](images/image-22.png)
- Uses another cross-attention layer, attending to **both visual and textual features**.
- Outputs updated **cross-modality queries**.

![alt text](images/image-24.png)

### 6. Loss (two parts)
![alt text](images/image-25.png)
- **Contrastive-style loss**: pulls the cross-modality queries close to the text features, creating a strong visual-text link.
- **Bounding-box regression loss** (DETR-like): detects the objects of interest.

### Key takeaway
- Many **fusion layers** are built into the architecture to create a **common feature space** between images and text. This is the main ingredient behind its strong **open-set detection**.