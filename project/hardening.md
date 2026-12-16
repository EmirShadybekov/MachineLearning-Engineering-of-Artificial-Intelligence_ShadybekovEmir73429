# Improving the classifier on blurred images

I compared noise, blur and brightness on 2,000 held-out validation images. Gaussian blur at radius 2 reduced accuracy from 92.40% to 66.15%, the lowest score. I fine-tuned a copy of the project CNN on 12,000 training examples for one epoch. Half of each batch received that blur.

| Class | Original errors | Errors after training |
|---|---:|---:|
| Shirt | 935 | 498 |
| Coat | 809 | 357 |
| Sandal | 654 | 65 |
| T-shirt | 153 | 228 |
| Pullover | 161 | 241 |

Each row covers 1,000 test images under the same blur. Total errors fell from 3,684 to 1,724. T-shirts and pullovers got worse, and clean accuracy fell by 0.60 points. I kept the original ONNX artifact as the default until the alternative is tested on real images.

[Weights](../Lab_11/results/hardened.pt) · [All class counts](../Lab_11/results/slices.csv) · [Model card](../Lab_11/model_card.md)

The saved weights load into OversizedFashionCNN. Run Lab_11/main.py to reproduce both variants and the group comparison.
