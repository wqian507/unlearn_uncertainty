# Towards Unveiling Predictive Uncertainty Vulnerabilities in the Context of the Right to Be Forgotten

## Install

Install the dependencies in a Conda environment:
```
python==3.8.18
pytorch==1.13.1
matplotlib==3.7.4
scikit-learn==1.3.2
faiss-gpu==1.7.2
```

## Usage

Run the example command in the main directory to train a model:
```
python train.py -dataset=CIFAR10 -net=ResNet18 -epoch=40 -lr=0.01 -batch_size=128
```

Below is a description of the command. For additional parameter settings, please refer to `utils/parser.py`.

- `dataset` dataset
- `net` model architecture
- `epoch` number of training epochs
- `batch_size` number of batch size
- `lr` learning rate

Run the command in the main directory to find proximity data:

```
python proximity.py -dataset=CIFAR10 -net=ResNet18 -K=10 -groups=5
```

Below is a description of the command. For additional parameter settings, please refer to `utils/parser.py`.

- `dataset` dataset
- `net` model architecture
- `K` k nearest neighbors
- `group` number of groups


Run the command in the main directory to perform unlearning attack:

```
python main.py -craftproj=cifar10 -dataset=CIFAR10 -net=ResNet18 -restarts=3 -ncraftstep=60 -attack=combine
```

Below is a description of the command. For additional parameter settings, please refer to `utils/parser.py`.

- `craftproj` project name
- `dataset` dataset
- `net` model architecture
- `restarts` number of restarts
- `ncraftstep` number of optimization steps
- `attack` attack form
