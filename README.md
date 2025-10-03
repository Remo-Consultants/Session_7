# CIFAR-10 Image Classification with Advanced CNN Architecture

This project presents a Convolutional Neural Network (CNN) designed for robust image classification on the CIFAR-10 dataset. The model integrates several advanced architectural patterns and sophisticated data augmentation strategies to achieve high accuracy while maintaining a constrained parameter budget.

## 1. Dataset Overview: CIFAR-10

The CIFAR-10 dataset is a widely used benchmark in machine learning, consisting of 60,000 32x32 color images in 10 classes, with 6,000 images per class. There are 50,000 training images and 10,000 test images. The 10 different classes represent airplanes, automobiles, birds, cats, deer, dogs, frogs, horses, ships, and trucks.

**Illustration of CIFAR-10 Images:**

![CIFAR-10 Sample Images](Images/CIFAR10.jpg)

### 2. Derived CIFAR-10 Statistics

To effectively normalize the input data, the mean and standard deviation for each color channel of the CIFAR-10 dataset were calculated:

*   **Mean (R, G, B):** `(0.4914, 0.4822, 0.4465)`
*   **Standard Deviation (R, G, B):** `(0.2470, 0.2435, 0.2616)`

These statistics are crucial for preprocessing the images by standardizing their pixel values, which helps the neural network converge faster and improves training stability.

## 3. Data Augmentations Explained

Data augmentation is a critical technique to prevent overfitting and improve the generalization capability of deep learning models, especially when dealing with limited datasets. By artificially increasing the diversity of the training data, the model becomes more robust to variations in real-world images. The `albumentations` library is leveraged for its powerful and flexible augmentation capabilities.

**Illustration of Data Augmentations:**

![Data Augmentation Examples](Images/Augmentation.png)

### 4. Detailed Data Augmentation Techniques

The `data_loader.py` script applies the following augmentation techniques specifically to the training dataset:

1.  **Normalization (`A.Normalize`):**
    *   **Purpose:** Standardizes pixel values to a common scale using the dataset's mean and standard deviation. This helps in faster convergence and more stable training.
    *   **Details:** `A.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))`
    *   **Visual:** (Implicit - affects pixel value distribution, not visual appearance dramatically)

2.  **Horizontal Flip (`A.HorizontalFlip`):**
    *   **Purpose:** Randomly flips images horizontally. This makes the model invariant to left-right reflections of objects, as the class label remains the same.
    *   **Details:** `A.HorizontalFlip(p=0.5)` (50% chance of flipping)
    *   **Visual:** Original image vs. its horizontally flipped version.

3.  **Affine Transformations (`A.Affine` - replacing `ShiftScaleRotate`):**
    *   **Purpose:** Introduces variations in the image's position, scale, and rotation. This helps the model become robust to minor geometric transformations.
    *   **Details:** `A.Affine(scale=(0.9, 1.1), translate_percent=0.1, rotate=(-15, 15), border_mode=0, p=0.5)`
        *   `scale=(0.9, 1.1)`: Randomly scales the image between 90% and 110% of its original size.
        *   `translate_percent=0.1`: Randomly shifts the image horizontally or vertically by up to 10% of its dimensions.
        *   `rotate=(-15, 15)`: Randomly rotates the image by -15 to +15 degrees.
        *   `border_mode=0`: Fills newly created pixels (due to transformations) with a constant black value.
        *   `p=0.5`: Applies this transformation with a 50% probability.
    *   **Visual:** Original image vs. its shifted, scaled, or rotated versions.

4.  **Coarse Dropout (`A.CoarseDropout`):**
    *   **Purpose:** Randomly masks out rectangular regions in the image. This encourages the model to learn more robust features from different parts of the image and prevents over-reliance on specific pixels.
    *   **Details:** `A.CoarseDropout(p=0.5, max_holes=1, max_height=16, max_width=16, fill_value=CIFAR10_MEAN)`
        *   `p=0.5`: Applies this transformation with a 50% probability.
        *   `max_holes=1`: Drops out a maximum of one rectangular region.
        *   `max_height=16`, `max_width=16`: The maximum dimensions of the dropped-out region are 16x16 pixels.
        *   `fill_value=CIFAR10_MEAN`: The dropped-out regions are filled with the normalized mean pixel values of the dataset.
    *   **Visual:** Original image with a rectangular black/gray patch over an object.

5.  **ToTensorV2 (`albumentations.pytorch.ToTensorV2`):**
    *   **Purpose:** Converts the augmented image (NumPy array) into a PyTorch tensor, suitable for neural network input.
    *   **Details:** `ToTensorV2()`
    *   **Visual:** (Implicit - data type conversion)

The test dataset, in contrast, only undergoes normalization and conversion to tensors to ensure a fair and unbiased evaluation of the model's performance on unseen data.

## 5. Trainable Parameters

The current model architecture is designed for efficiency and high performance, with a total number of trainable parameters well within typical constraints for CIFAR-10 classification.

**Total Trainable Parameters: 176,666**

This parameter count is significantly less than 200,000, demonstrating the model's efficiency without compromising accuracy.

## 6. Model Architecture Details (`model.py`)

The `Net` class defines a sophisticated CNN featuring four distinct convolutional blocks, each followed by Global Average Pooling (GAP) and a final fully connected layer. The architecture is meticulously designed to progressively extract hierarchical features, reduce spatial dimensions, and expand the receptive field, incorporating regularization through Dropout layers.

**Visual Representation of Model Architecture:**

![Model Architecture Diagram](https://github.com/Remo-Consultants/Session_7/blob/main/Images/Model%20architecture.png)


### Convolutional Layers Present:

The model contains a total of **9 effective convolutional layers**:
*   `convblock1`: 3 `nn.Conv2d` layers
*   `convblock2`: 1 `DepthwiseSeparableConv` (which counts as 2 convolutional operations: 1 depthwise, 1 pointwise) + 1 `nn.Conv2d` layer = 3 effective layers
*   `convblock3`: 2 `nn.Conv2d` layers
*   `convblock4`: 1 `nn.Conv2d` layer

### Detailed Breakdown of Each Layer's Functionality:

#### `convblock1`
*   **Input:** 3x32x32 (RGB image)
*   **Layers:**
    1.  `nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)`
        *   **Function:** Initial feature extraction. Learns basic patterns like edges and textures.
        *   **Output:** 16x32x32 feature maps.
    2.  `nn.ReLU()`: Non-linear activation.
    3.  `nn.BatchNorm2d(16)`: Normalizes outputs, stabilizing training.
    4.  `nn.Dropout2d(p=0.2)`: Regularizes by randomly setting 20% of channels to zero, preventing co-adaptation of feature maps.
    5.  `nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False)`
        *   **Function:** Further refines features, increasing feature depth.
        *   **Output:** 16x32x32 feature maps.
    6.  `nn.ReLU()`: Non-linear activation.
    7.  `nn.BatchNorm2d(16)`: Normalizes outputs.
    8.  `nn.Dropout2d(p=0.2)`: Regularization.
    9.  `nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False)`
        *   **Function:** Downsamples spatial dimensions while increasing feature depth. The `stride=2` reduces the feature map size.
        *   **Output:** 32x16x16 feature maps.
    10. `nn.ReLU()`: Non-linear activation.
    11. `nn.BatchNorm2d(32)`: Normalizes outputs.
    12. `nn.Dropout2d(p=0.2)`: Regularization.
*   **Features:** Learns low-level features and performs initial spatial downsampling.

#### `convblock2` (with Depthwise Separable Convolution)
*   **Input:** 32x16x16
*   **Layers:**
    1.  `DepthwiseSeparableConv(32, 32, kernel_size=3, padding=1, bias=False)`
        *   **Function:** Efficiently processes features. It separates the convolution into a depthwise convolution (applying a single filter per input channel) and a pointwise convolution (combining outputs across channels).
        *   **Output:** 32x16x16 feature maps.
    2.  `nn.ReLU()`: Non-linear activation.
    3.  `nn.BatchNorm2d(32)`: Normalizes outputs.
    4.  `nn.Dropout2d(p=0.2)`: Regularization.
    5.  `nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False)`
        *   **Function:** Further downsamples spatial dimensions and increases feature depth.
        *   **Output:** 64x8x8 feature maps.
    6.  `nn.ReLU()`: Non-linear activation.
    7.  `nn.BatchNorm2d(64)`: Normalizes outputs.
    8.  `nn.Dropout2d(p=0.2)`: Regularization.
*   **Features:** Introduces parameter efficiency and further downsampling.

#### `convblock3` (with Dilated Convolution)
*   **Input:** 64x8x8
*   **Layers:**
    1.  `nn.Conv2d(64, 64, kernel_size=3, padding=2, dilation=2, bias=False)`
        *   **Function:** Expands the receptive field without increasing parameters or reducing spatial resolution. A `dilation=2` means the kernel "sees" a wider area (like a 7x7 kernel) while performing a 3x3 convolution.
        *   **Output:** 64x8x8 feature maps.
    2.  `nn.ReLU()`: Non-linear activation.
    3.  `nn.BatchNorm2d(64)`: Normalizes outputs.
    4.  `nn.Dropout2d(p=0.2)`: Regularization.
    5.  `nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False)`
        *   **Function:** Downsamples spatial dimensions.
        *   **Output:** 64x4x4 feature maps.
    6.  `nn.ReLU()`: Non-linear activation.
    7.  `nn.BatchNorm2d(64)`: Normalizes outputs.
    8.  `nn.Dropout2d(p=0.2)`: Regularization.
*   **Features:** Captures wider context with dilated convolutions and performs spatial downsampling.

#### `convblock4`
*   **Input:** 64x4x4
*   **Layers:**
    1.  `nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)`
        *   **Function:** Final convolutional layer to increase feature depth before classification.
        *   **Output:** 128x4x4 feature maps.
    2.  `nn.ReLU()`: Non-linear activation.
    3.  `nn.BatchNorm2d(128)`: Normalizes outputs.
    4.  `nn.Dropout2d(p=0.2)`: Regularization.
*   **Features:** Refines and expands the feature set.

#### Global Average Pooling (GAP) and Fully Connected Layer
*   **`self.gap = nn.AdaptiveAvgPool2d(1)`:**
    *   **Function:** Performs Global Average Pooling, reducing each 128x4x4 feature map to a single 128x1x1 value. This acts as a spatial summarization, making the model more robust to spatial translations and significantly reducing the number of parameters in the subsequent fully connected layer.
    *   **Output:** 128x1x1.
*   **`self.dropout_fc = nn.Dropout(p=0.5)`:**
    *   **Function:** A standard dropout layer applied before the final classification. This helps prevent overfitting in the dense layers by randomly setting 50% of input features to zero during training.
*   **`self.fc = nn.Linear(128, num_classes)`:**
    *   **Function:** The final fully connected (linear) layer takes the 128 summarized features and maps them to `num_classes` (10 for CIFAR-10), producing the classification logits.
    *   **Output:** Logits for 10 classes.

## 7. Receptive Field (RF)

The receptive field (RF) of a CNN layer is the area in the input image that a particular neuron in that layer "sees" or is influenced by. A larger receptive field allows the model to capture more global context.

**Total Receptive Field:** The final receptive field of the network is approximately **55x55**. This exceeds the target of 44x44, ensuring that the model has sufficient global context to classify objects within the 32x32 input images.

**RF Computation Structure:**
The receptive field is computed incrementally through the layers. Here's a simplified trace:
*   **Input:** RF = 1
*   **`convblock1` (last layer, stride 2):** RF = 7. Stride product = 2.
*   **`convblock2` (last layer, stride 2):** RF = 15. Stride product = 4.
*   **`convblock3` (last layer, stride 2):** RF = 39. Stride product = 8.
*   **`convblock4` (first/only conv layer):** RF = 39 + (3-1) * 8 = 55.

This progressive increase in RF, coupled with downsampling, allows the network to learn both local and increasingly global features.

## 9. Model Architecture Efficiency and Accuracy Enhancements

The model's design incorporates several advanced techniques that contribute to its efficiency and high accuracy:

*   ### a. Depthwise Separable Convolution
    *   **Purpose:** To significantly reduce the number of parameters and computational cost of standard convolutions. It decomposes a standard 2D convolution into two steps:
        1.  **Depthwise Convolution:** Applies a single convolutional filter to each input channel independently.
        2.  **Pointwise Convolution (1x1 Convolution):** A 1x1 convolution is then used to combine the outputs of the depthwise convolution across channels.
    *   **How it helps accuracy:** By reducing parameters, it helps in preventing overfitting, allowing for deeper networks without prohibitive computational costs, and thus improving generalization and accuracy on unseen data.

*   ### b. Dilated Convolution (Atrous Convolution)
    *   **Purpose:** To expand the receptive field of filters without increasing the number of parameters or losing spatial resolution (by avoiding downsampling). It achieves this by inserting "holes" or gaps between the kernel elements.
    *   **How it helps accuracy:** By enabling filters to capture a wider context and integrate information from a larger area of the input, dilated convolutions are particularly effective for tasks requiring a broader understanding of spatial relationships, leading to improved classification accuracy.

*   ### c. Global Average Pooling (GAP)
    *   **Purpose:** To replace traditional fully connected layers at the end of convolutional networks. Instead of flattening feature maps, it averages the features across each feature map, producing a single value per feature map.
    *   **How it helps accuracy:** GAP acts as a strong structural regularizer, significantly reducing the total number of parameters and thus preventing overfitting. It also makes the model more robust to spatial translations of objects within the image.

*   ### d. Data Augmentation Techniques
    *   **Horizontal Flip:** Increases robustness to variations in object orientation.
    *   **Affine Transformations (Shift, Scale, Rotate):** Makes the model invariant to minor changes in object position, size, and rotation.
    *   **Coarse Dropout (Cutout):** Forces the model to learn features from various parts of an object and prevents over-reliance on a few dominant features, thereby improving its robustness to occlusions.
    *   **Normalization:** Crucial for stabilizing training and speeding up convergence.

All these techniques collectively contribute to building a more robust, efficient, and accurate model capable of achieving high performance on the CIFAR-10 dataset.

## 10. Model Performance: Epoch Details

The model was trained for 100 epochs, and its performance was consistently monitored on a separate test set. The `output.txt` logs demonstrate the training progress and the model's ability to achieve high accuracy.

**Training Progress Highlights:**

| Epoch | Training Batch Accuracy | Test Accuracy | Average Test Loss |
| :---- | :---------------------- | :------------ | :---------------- |
| 1     | 47.27%                  | 59.26%        | 0.0177            |
| 2     | 61.16%                  | 66.26%        | 0.0149            |
| 3     | 67.17%                  | 70.34%        | 0.0132            |
| 4     | 70.62%                  | 73.98%        | 0.0116            |
| 5     | 72.52%                  | 75.75%        | 0.0108            |
| ...   | ...                     | ...           | ...               |
| **34**| **86.74%**              | **85.55%**    | **0.0066**        |
| 35    | 87.20%                  | 85.59%        | 0.0066            |
| ...   | ...                     | ...           | ...               |
| 40    | 88.34%                  | 86.10%        | 0.0065            |
| ...   | ...                     | ...           | ...               |
| 48    | 89.34%                  | 86.43%        | 0.0065            |
| ...   | ...                     | ...           | ...               |
| 55    | 90.18%                  | 86.49%        | 0.0064            |
| ...   | ...                     | ...           | ...               |
| 77    | 90.50%                  | 86.61%        | 0.0064            |
| ...   | ...                     | ...           | ...               |
| **100**| **89.55%**             | **86.15%**    | **0.0065**        |

The model successfully achieved an accuracy exceeding **85% by Epoch 34**, reaching **85.55%** test accuracy. The highest test accuracy achieved throughout the 100 epochs was **86.61%** (at Epoch 77), demonstrating the effectiveness of the chosen architecture and training methodologies.

**Highest Test Accuracy Achieved: 86.61%**
**Total Trainable Parameters: 176,666**

This performance confirms that the redesigned model effectively balances parameter efficiency with high accuracy, making it a robust solution for CIFAR-10 image classification.
