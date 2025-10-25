# How GradCAM Heatmaps Work and How to Read Them

## What is a GradCAM Heatmap?
A GradCAM (Gradient-weighted Class Activation Mapping) heatmap is a visualization technique that highlights the regions of an input image that are most important for a neural network's prediction. It helps you understand **where** the model is "looking" when making its decision.

## How is the Heatmap Generated?
1. **Forward Pass:** The image is passed through the model to get a prediction.
2. **Backward Pass:** The gradient of the predicted class score (e.g., "ai" or "real") is computed with respect to the feature maps of a chosen convolutional layer (usually the last one).
3. **Weighting:** The gradients are averaged (pooled) to get importance weights for each feature map channel.
4. **Combination:** The feature maps are weighted by these importance values and summed to produce a coarse heatmap.
5. **ReLU & Normalization:** The heatmap is passed through a ReLU (to keep only positive influences) and normalized.
6. **Overlay:** The heatmap is resized to the input image size and overlaid (often with a color map) on the original image.

## How to Read the Heatmap
- **Red/Yellow Areas:** These are the regions that contributed **most** to the model's prediction for the selected class (e.g., "ai" or "real").
- **Blue/Cold Areas:** These regions had **little or no influence** on the prediction.
- **Interpretation:** The model "focused" on the red/yellow areas when deciding its output. For example, if the model predicts "ai" and the heatmap highlights the background, it means the background influenced the "ai" prediction.

## Important Notes
- **The heatmap does NOT tell you which class is present.** It only shows which parts of the image were important for the model's current prediction.
- **If the model is wrong, the heatmap shows what led it to the wrong answer.**
- **If the model is correct, the heatmap shows what led it to the right answer.**
- **The heatmap is always for the predicted class, not for all classes at once.**

## Example
- If you upload a "real" image and the model predicts "ai", the heatmap shows what parts of the image made the model think it was "ai".
- If you upload an "ai" image and the model predicts "ai", the heatmap shows what parts of the image made the model confident it was "ai".

## Summary
- **Red/yellow = important for the prediction.**
- **Blue = not important.**
- **The heatmap is a window into the model's "attention" for its current decision.**
