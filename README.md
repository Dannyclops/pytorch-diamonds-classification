# Diamond Color Classification

Daniel Ikeoluwa Akosile built a fully connected neural network and a PyTorch version for Deep Learning coursework at Istanbul Technical University. Both predict diamond color (E, H, or J) from carat and price.

[diamonds_pytorch.ipynb](diamonds_pytorch.ipynb) contains the PyTorch experiment and saved results from the submitted notebook. [classify.py](classify.py) runs the same experiment from the command line.

## Method

- Use the first 500 observations in classes E, H, and J from the seaborn Diamonds dataset.
- Fit a 2 → 16 → 3 network for 30 epochs using RMSprop. Compare hidden-layer activations in the NumPy implementation, then train the ReLU network in PyTorch.
- Evaluate on the same ten shuffled folds. Fit the feature scaler on each training fold and apply it to the corresponding validation fold.

## Submitted results

| Model or baseline | Mean validation accuracy | Fold standard deviation |
| --- | ---: | ---: |
| Majority class | 59.0% | |
| NumPy + ReLU | 65.6% | 8.1 pp |
| NumPy + sigmoid | 63.6% | 8.2 pp |
| NumPy + softplus | 62.6% | 7.6 pp |
| PyTorch + ReLU | 66.6% | 7.4 pp |

The NumPy ReLU model correctly classified 278 of 295 E samples, 48 of 157 H samples, and 2 of 48 J samples across the validation folds. Class J recall was 4.2%, so the overall score masks weak performance on the rarest color.

![Mean training and validation loss for the submitted PyTorch run](figures/pytorch-cross-validation-loss.png)

## Run locally

Download [diamonds.csv](https://github.com/mwaskom/seaborn-data/blob/master/diamonds.csv). Place it in the repository root to run the notebook, or pass its path to the script.

```bash
python -m pip install -r requirements.txt
python classify.py /path/to/diamonds.csv
```
