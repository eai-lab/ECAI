# ECAI: Efficient Convolution Activation Inversion for Constant-Memory Convolutional Neural Networks Training in AISTATS 2026

<div style="text-align: center;">
    <img src="overview_of_our_method_.jpg" alt="Example Image" style="width: 48%; height: auto;">
</div>

## Abstract
We propose a novel approach that achieves constant activation memory usage during the training of convolutional neural networks (CNNs), addressing a key memory bottleneck in the backward pass. By reconstructing activations required for gradient matrix calculation through the proposed efficient convolution activation inversion (ECAI) rather than storing them in memory during forward pass, it becomes possible to maintain constant activation memory usage across convolution layers. We formulate the activation inversion problem as a set of $n$ systems of linear equations derived from forward convolution operations, and solve them with an accelerated method that achieves $\mathcal{O}(n^2)$ complexity. The proposed approach enables memory-constrained mobile, edge, and embedded devices to perform CNN training without a growth of activation memory over the model capacity while also enhancing training memory efficiency for large-sized images on commercial GPUs. The experimental results demonstrate that the proposed approach maintains constant activation memory by reusing a fixed memory space, improving memory efficiency without degradation in model accuracy. The memory savings achieved by the proposed method increase when using more convolution layers, potentially achieving near-zero activation (e.g., $30\times$ or more activation memory reduction in specific setups).

## Setting
1. A6000 / RTX 3090 :
   ```
   cuda        : 11.8 
   torch       : 1.14.0a0+410ce96
   ```

2. Jetson Nano : 
   ```
   Jetpack     : 4.6.1
   torch       : 1.10.0a0
   ```
## Simple setup guide

1. To install using the torch extension, please follow the steps below.
```
python setup.py clean
python setup.py build
python setup.py install
```

2. After the installation is complete, you can run 'sample.py' to test the our method.
```
python sample.py
```
