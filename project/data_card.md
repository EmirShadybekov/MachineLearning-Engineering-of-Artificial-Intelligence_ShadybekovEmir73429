# Fashion-MNIST data

[Zalando Research](https://github.com/zalandoresearch/fashion-mnist) provides 70,000 grayscale clothing images in ten categories. Each image has 28 × 28 pixels. The loader splits the official 60,000 training images into 55,000 training and 5,000 validation examples with seed 42. The official 10,000 test examples are kept separate.

Pixel values are divided by 255, centered at 0.2860 and scaled by 0.3530. The normalized test tensor digest is recorded in [metrics.json](metrics.json). The [Lab 4 data card](../Lab_04/data_card.md) covers the separate Adult dataset used for group comparisons.

The images have a uniform background and limited resolution. Accuracy on these examples cannot predict performance on customer photos with clutter, multiple items or unfamiliar clothing. Do not retain identifiable customer images for this demonstration.
