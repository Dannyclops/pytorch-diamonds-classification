# Diamond Color Classification in PyTorch

Daniel Ikeoluwa Akosile developed this experiment in Deep Learning coursework at Istanbul Technical University. The task was to predict diamond color (E, H, or J) from carat and price using a small fully connected network.

This repository is a standalone reconstruction from the recorded experiment settings. The original submitted notebook was not available when this version was assembled, so the original experiment and the measurements from this reconstruction are listed separately.

## Method

- Select the first 500 rows of the seaborn Diamonds dataset whose color is E, H, or J.
- Train a 2 → 16 → 3 network for 30 epochs with RMSprop and a learning rate of 0.02. Compare ReLU, sigmoid, and softplus.
- Use the same shuffled ten folds for every comparison. Fit the feature scaler using each training fold alone.
- Report accuracy and an out-of-fold confusion matrix. The classes are imbalanced, so compare with the training-fold majority baseline and inspect errors by class.

## Validation results

| Model or baseline | Recorded coursework | Standalone PyTorch run |
| --- | ---: | ---: |
| Majority class | 59.0% | 59.0% |
| ReLU | 65.6% | 66.6% |
| Sigmoid | 63.6% | 64.4% |
| Softplus | 62.6% | 66.4% |

The original ReLU run correctly classified 278 of 295 E samples, 48 of 157 H samples, and 2 of 48 J samples. The gain in overall accuracy therefore still left serious errors on the least frequent class.

## Run locally

Install the dependencies and download [diamonds.csv](https://github.com/mwaskom/seaborn-data/blob/master/diamonds.csv) separately.

```bash
python -m pip install -r requirements.txt
python classify.py /path/to/diamonds.csv
```
