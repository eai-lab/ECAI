import torch
import torch.nn as nn
import activation_inverison

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Configure the convolution layer and input parameters arbitrarily.
batch_size      = 3
input_channel   = 3
input_length    = 64
stride          = 1
padding         = 0
dilation        = 1
output_channel  = 12
kernel_size     = 2

# Generate sample input data.
input_sample = torch.rand(batch_size, input_channel, input_length, input_length, device=device)

# Create a random convolution layer.
convolution_layer = nn.Conv2d(input_channel, output_channel, kernel_size=kernel_size, bias=False).to(device)

# Utilize intermediate outputs to verify the behavior of a single layer.
output_sample = convolution_layer(input_sample)

# Extract information from the layer to prepare for inversion using the kernel.
values = torch.tensor([stride, padding, dilation, 0, input_length, input_length], device = device)
valuse_forward = torch.tensor([stride, output_channel, output_sample.shape[-2], output_sample.shape[-1], kernel_size, kernel_size, padding], device = device)

# Identify and store elements required under the conditions of our method.
if (kernel_size*kernel_size*input_channel > output_channel):
    saved_input = activation_inverison.forward(input_sample, valuse_forward)
else:
    saved_input = torch.empty(0, 0).to(device)

# Use the stored elements and apply a our method to compute the inversion input.
inversion_input = activation_inverison.backward(convolution_layer.weight.data, output_sample, saved_input, values, torch.empty(0).to(device))

# Calculate the error between the original input and the reconstructed input.
cos_sim = torch.nn.functional.cosine_similarity(input_sample.view(1, -1), inversion_input.view(1, -1))
mae = torch.mean(torch.abs(input_sample - inversion_input))
mse = torch.mean((input_sample - inversion_input) ** 2)

print(f"Cosine Similarity: {cos_sim.item()}")
print(f"MAE: {mae.item()}")
print(f"MSE: {mse.item()}")
