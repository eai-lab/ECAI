#include <torch/extension.h>

#include <vector>
#include <iostream>
#include <stdio.h>
#include <stdlib.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

namespace {
    __global__ void flatten_filter(const double *original_filter, double *flatten_filter, double *seperate_filter,
        int output_channel, int kernel_height, int kernel_width,
        int gap, int number_of_each_conv, int flag) {

        int channel_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (channel_idx < number_of_each_conv * output_channel) {
            int idx_x = channel_idx / output_channel;
            int idx_y = channel_idx % output_channel;
            
            int w = idx_x / (kernel_height * kernel_width);
            int remainder = idx_x % (kernel_height * kernel_width);
            int h = remainder / kernel_height;
            int o = remainder % kernel_height;
            int o_idx = (idx_y * number_of_each_conv) + (w * kernel_height * kernel_width) + (h * kernel_width) + o;
            
            if (flag == 1) {
                if (idx_x < output_channel && idx_y < output_channel) {
                    int f_idx = (idx_y * output_channel) + idx_x;
                    flatten_filter[f_idx] = original_filter[o_idx];
                } else {
                    int f_idx = (idx_y * gap) + (idx_x - output_channel);
                    seperate_filter[f_idx] = original_filter[o_idx];
                }
                __syncthreads();
            } else {
                if(idx_x < number_of_each_conv && idx_y < number_of_each_conv) {
                    int f_idx = (idx_y * number_of_each_conv) + idx_x;
                    flatten_filter[f_idx] = original_filter[o_idx];
                }
                __syncthreads();
            }
            __syncthreads();
        }
    }

    __global__ void select_input(const float *input, float *saved_input, 
        int output_height, int output_width,
        int input_channel, int input_height, int input_width,
        int kernel_height, int kernel_width, int stride,
        int w_number_of_patch_input,
        int high, int gap, int number_of_each_conv, 
        int total_patch, int batch_size) {
    
        int channel_idx = blockIdx.x * blockDim.x + threadIdx.x;
        int batch_idx = blockIdx.y * blockDim.y + threadIdx.y;
        
        if (channel_idx < high && batch_idx < batch_size) {
            for (int patch_idx = 0; patch_idx < total_patch; patch_idx++) {
                int patch_height = (patch_idx / w_number_of_patch_input) * (kernel_height / stride);
                int patch_width = (patch_idx % w_number_of_patch_input) * (kernel_width / stride);

                if (patch_height > output_height-1) patch_height = output_height-1;
                if (patch_width > output_width-1) patch_width = output_width-1;

                int in_ch = channel_idx/(kernel_height*kernel_width); 
                int in_h = ((channel_idx % (kernel_height*kernel_width))/kernel_width) + patch_height*stride;
                int in_w = ((channel_idx % (kernel_height*kernel_width))%kernel_width) + patch_width*stride;
                int idx = (batch_idx * input_channel * input_height * input_width) + (in_ch * input_height * input_width) + (in_h* input_width) + in_w;
                
                if (channel_idx > number_of_each_conv-gap-1) {
                    saved_input[(batch_idx*total_patch*gap)+(patch_idx*gap) + (channel_idx-(number_of_each_conv-gap))] = input[idx];
                }
                __syncthreads();
            }
        }
    }
    
    
    __global__ void constant_ell(
        const float *saved_input, double *output, const double *seperate_flatten_filter,
        int output_channel, int output_height, int output_width,
        int w_number_of_patch_input, int kernel_height, int kernel_width, int stride,
        int gap, int total_patch, int batch_size) {

        int x_idx = blockIdx.x * blockDim.x + threadIdx.x;
        int batch_idx = blockIdx.y * blockDim.y + threadIdx.y;

        if (x_idx < output_channel && batch_idx < batch_size) {
            for (int patch_idx = 0; patch_idx < total_patch; patch_idx++) {
                float sum = 0.0f;
                for (int k = 0 ; k < gap; k++){
                    sum += seperate_flatten_filter[x_idx*gap+k]*saved_input[(batch_idx*gap*total_patch)+(patch_idx*gap)+k];
                }
                __syncthreads();

                int patch_height = (patch_idx / w_number_of_patch_input) * (kernel_height / stride);
                int patch_width = (patch_idx % w_number_of_patch_input) * (kernel_width / stride);

                if (patch_height > output_height-1) patch_height = output_height-1;
                if (patch_width > output_width-1) patch_width = output_width-1;
                
                int output_idx = batch_idx*(output_channel*output_height*output_width)+ x_idx*(output_height*output_width)+(patch_height*output_width)+patch_width;
                output[output_idx] -= sum;
                __syncthreads();
            }
            __syncthreads();
        }
    }
    
    __global__ void bias_ell(
        const float *bias, double *output,
        int output_channel, int output_height, int output_width,
        int w_number_of_patch_input, int kernel_height, int kernel_width, int stride,
        int total_patch, int batch_size) {

        int x_idx = blockIdx.x * blockDim.x + threadIdx.x;
        int batch_idx = blockIdx.y * blockDim.y + threadIdx.y;
        
        if (x_idx < output_channel && batch_idx < batch_size) {
            for (int patch_idx = 0; patch_idx < total_patch; patch_idx++) {
        
                int patch_height = (patch_idx / w_number_of_patch_input) * (kernel_height / stride);
                int patch_width = (patch_idx % w_number_of_patch_input) * (kernel_width / stride);
                if (patch_height > output_height-1) patch_height = output_height-1;
                if (patch_width > output_width-1) patch_width = output_width-1;
                int output_idx = batch_idx*(output_channel*output_height*output_width)+ x_idx*(output_height*output_width)+(patch_height*output_width)+patch_width;
                
                output[output_idx] -= bias[x_idx];
                __syncthreads();
            }
            __syncthreads();
        }
    }

    __global__ void align_output(double* output, double* matrix, float* d_saved_input, float* d_inversion_list, 
        int output_channel, int output_height, int output_width, int kernel_height, int kernel_width,
        int stride, int w_number_of_patch_input,
        int input_channel, int input_height, int input_width,
        int total_patch, int low, int high, int gap, int batch_size){
        
        int channel_idx = blockIdx.x * blockDim.x + threadIdx.x;
        int batch_idx = blockIdx.y * blockDim.y + threadIdx.y;

        if (channel_idx < high && batch_idx < batch_size) {
            for (int patch_idx = 0; patch_idx < total_patch; patch_idx++) {
                int patch_height = (patch_idx / w_number_of_patch_input) * (kernel_height / stride);
                int patch_width = (patch_idx % w_number_of_patch_input) * (kernel_width / stride);

                if (patch_height > output_height-1) patch_height = output_height-1;
                if (patch_width > output_width-1) patch_width = output_width-1;

                int in_ch = channel_idx/(kernel_height*kernel_width);
                int in_h = ((channel_idx % (kernel_height*kernel_width))/kernel_width) + patch_height*stride;
                int in_w = ((channel_idx % (kernel_height*kernel_width))%kernel_width) + patch_width*stride;

                int idx = (batch_idx * input_channel * input_height * input_width) + (in_ch * input_height * input_width) + (in_h* input_width) + in_w;
                
                if (channel_idx < low) {
                    double sum = 0.0;
                    for (int i = 0; i < low; i ++) {
                        int output_idx = (batch_idx*output_channel*output_height*output_width)+ (i*output_height*output_width)+(patch_height*output_width)+patch_width;
                        sum += matrix[channel_idx*low + i] * output[output_idx];
                    }
                    d_inversion_list[idx] = static_cast<float>(sum);
                } else {
                    if (gap > 0) {
                        d_inversion_list[idx] = static_cast<float>(d_saved_input[(batch_idx*gap*total_patch) + (gap*patch_idx) + (channel_idx-low)]);
                    }
                }
                __syncthreads();
            }
            __syncthreads();
        }
    }
    
    __global__ void GE_under(double *filter, double *matrix, int low){
        const uint x_idx = blockIdx.x * blockDim.x + threadIdx.x;
        int row, column;
        if (x_idx < low) {
            matrix[x_idx * low + x_idx ] = 1.0;
            __syncthreads();
            for (row = 0; row < low; row++) {
                const double diag = filter[row*low+row];
                if (diag == 0.0f) continue;
                __syncthreads();
                matrix[row*low + x_idx] /= diag; 
                filter[row*low + x_idx] /= diag; 
                __threadfence();
                
                for (column = 0; column < low; column++) {
                    if (column == row ) continue;
                    const double pivot = filter[column * low + row]; 
                    __syncthreads();
                    matrix[column * low + x_idx] -= matrix[row * low + x_idx] * pivot;
                    filter[column * low + x_idx] -= filter[row * low + x_idx] * pivot; 
                    __threadfence();
                }
            }   
        }
    }

    __global__ void GE_over(double *filter, double *matrix, int low){
        cg::grid_group grid = cg::this_grid();
        const uint x_idx = blockIdx.x * blockDim.x + threadIdx.x;
        int row, column;
        if (x_idx < low) {
            matrix[x_idx * low + x_idx ] = 1.0;
            grid.sync();
            __syncthreads();
            for (row = 0; row < low; row++) {
                const double diag = filter[row*low+row];
                if (diag == 0.0f) continue;
                grid.sync();
                __syncthreads();
                matrix[row*low + x_idx] /= diag; 
                filter[row*low + x_idx] /= diag; 
                __threadfence();
                
                for (column = 0; column < low; column++) {
                    if (column == row ) continue;
                    const double pivot = filter[column * low + row]; 
                    grid.sync();
                    __syncthreads();
                    matrix[column * low + x_idx] -= matrix[row * low + x_idx] * pivot;
                    filter[column * low + x_idx] -= filter[row * low + x_idx] * pivot; 
                    __threadfence();
                }
            }
        }
    }
}

torch::Tensor inversion_forward(
    const torch::Tensor input,
    const torch::Tensor values) {

    auto input_double = input.to(torch::kFloat);
    float* d_input = input_double.data_ptr<float>();
    
    int batch_size      = input.size(0);
    int input_channel   = input.size(1);
    int input_height    = input.size(-2);
    int input_width     = input.size(-1);

    int stride          = values[0].item<int>(); 
    int output_channel  = values[1].item<int>(); 
    int output_height   = values[2].item<int>(); 
    int output_width    = values[3].item<int>(); 
    int kernel_height   = values[4].item<int>(); 
    int kernel_width    = values[5].item<int>(); 
    int padding         = values[6].item<int>(); // 
    
    int h_number_of_patch_input = (input_height-padding)  / ((kernel_height / stride) * stride);
    int w_number_of_patch_input = (input_width-padding)   / ((kernel_width / stride) * stride); 

    if (input_height-(padding)    > ((h_number_of_patch_input-1) *((kernel_height / stride) * stride))+kernel_height) h_number_of_patch_input = h_number_of_patch_input+1;
    if (input_width-(padding)     > ((w_number_of_patch_input-1) *((kernel_width / stride)  * stride))+kernel_width) w_number_of_patch_input = w_number_of_patch_input+1;
    
    int total_patch = h_number_of_patch_input * w_number_of_patch_input;

    const int number_of_each_conv = input_channel*kernel_height*kernel_width;

    int gap = number_of_each_conv-output_channel;
    if (gap < 0) gap = 0;
    
    int high = output_channel;
    if (output_channel < number_of_each_conv) high = number_of_each_conv;

    float* d_saved_input = nullptr;
    size_t size_saved_input = batch_size * gap * total_patch * sizeof(float);
    cudaMalloc(&d_saved_input, size_saved_input);

    dim3 threadsPerBlock(1024, 1);
    const int num_block_high = (high + threadsPerBlock.x - 1) / threadsPerBlock.x;
    dim3 numblocks_high(num_block_high, batch_size); 

    if (gap > 0) {
        select_input<<<numblocks_high, threadsPerBlock>>>(
            d_input, d_saved_input,
            output_height, output_width,
            input_channel, input_height, input_width,
            kernel_height, kernel_width, stride,
            w_number_of_patch_input,
            high, gap, number_of_each_conv,
            total_patch, batch_size
        );
        cudaDeviceSynchronize();
    }

    torch::Tensor data_tensor = torch::from_blob(
        d_saved_input,
        {batch_size, total_patch, gap},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)
    ).clone();

    cudaFree(d_saved_input);    
    return data_tensor;
}

torch::Tensor inversion_backward(
  const torch::Tensor filter,
  const torch::Tensor output,
  const torch::Tensor input,
  const torch::Tensor values,
  const torch::Tensor bias) {

    auto weight_double = filter.to(torch::kDouble);
    auto output_double = output.to(torch::kDouble);
    auto input_float = input.to(torch::kFloat);
    auto bias_float = bias.to(torch::kFloat);

    double* d_filter = weight_double.data_ptr<double>();
    double* d_output = output_double.data_ptr<double>();
    float* d_input = input_float.data_ptr<float>();
    float* d_bias = bias_float.data_ptr<float>();

    int stride = values[0].item<int>();
    int padding = values[1].item<int>();
    int dilation = values[2].item<int>();
    int bias_bool = values[3].item<int>();
    int input_width = values[4].item<int>();
    int input_height = values[5].item<int>();
    
    int output_channel  = filter.size(0);
    int output_height   = output.size(-2);
    int output_width    = output.size(-1);

    int kernel_height   = filter.size(-2);
    int kernel_width    = filter.size(-1);
    int batch_size      = output.size(0);

    int input_channel   = filter.size(1);

    int h_number_of_patch_input = (input_height-padding)  / ((kernel_height / stride) * stride);
    int w_number_of_patch_input = (input_width-padding)   / ((kernel_width / stride) * stride);

    if (input_height-padding    > ((h_number_of_patch_input-1) *((kernel_height / stride) * stride))+kernel_height) h_number_of_patch_input = h_number_of_patch_input+1;
    if (input_width-padding     > ((w_number_of_patch_input-1) *((kernel_width / stride)  * stride))+kernel_width) w_number_of_patch_input = w_number_of_patch_input+1;

    int total_patch = h_number_of_patch_input * w_number_of_patch_input;
    
    const int number_of_each_conv = input_channel*kernel_height*kernel_width;
    
    int gap = number_of_each_conv-output_channel;
    if (gap < 0) gap = 0;
    
    int high = output_channel;
    if (output_channel < number_of_each_conv) high = number_of_each_conv;

    int low = output_channel;
    if (output_channel > number_of_each_conv) low = number_of_each_conv;

    int conv_high_flag;
    if (output_channel < number_of_each_conv) conv_high_flag = 1;
    else conv_high_flag = 0;
    int patch_idx_num = (total_patch / low) + 1;
    
    double* d_ge_filter;
    size_t size_flatten_ge_filter = low * low * sizeof(double);
    cudaMalloc((void**)&d_ge_filter, size_flatten_ge_filter);
    
    double* d_matrix;
    cudaMalloc((void**)&d_matrix, size_flatten_ge_filter);
    cudaMemset(d_matrix, 0.0, size_flatten_ge_filter);
    
    double* d_saved_filter = nullptr;
    size_t size_flatten_saved_filter = output_channel * gap * sizeof(double);
    cudaMalloc((void**)&d_saved_filter, size_flatten_saved_filter);

    float* d_inversion_input;
    size_t size_inversion_input = input_channel * batch_size * input_height * input_width * sizeof(float);
    cudaMalloc((void**)&d_inversion_input, size_inversion_input);

    dim3 threadsPerBlock(1024);
    
    const int num_block_high = (high + threadsPerBlock.x - 1) / threadsPerBlock.x;
    const int num_block_filter = ((output_channel*number_of_each_conv) + threadsPerBlock.x - 1) / threadsPerBlock.x;
    const int num_block = ((low) + threadsPerBlock.x - 1) / threadsPerBlock.x;
    
    dim3 numblocks(num_block, 1); 
    dim3 numblocks_high(num_block_high, batch_size); 
    dim3 numblocks_filter(num_block_filter, 1); 

    flatten_filter<<<numblocks_filter, threadsPerBlock>>>(
        d_filter, d_ge_filter, d_saved_filter,
        output_channel, kernel_height, kernel_width,
        gap, number_of_each_conv, conv_high_flag
        );
    cudaDeviceSynchronize();
    
    if (bias_bool == 1) {
        bias_ell<<<numblocks_high, threadsPerBlock>>>(
            d_bias, d_output,
            output_channel, output_height, output_width,
            w_number_of_patch_input, kernel_height, kernel_width, stride,
            total_patch, batch_size
        );
        cudaDeviceSynchronize();
    }

    if (gap > 0) {
        constant_ell<<<numblocks_high, threadsPerBlock>>>(
            d_input, d_output, d_saved_filter,
            output_channel, output_height, output_width,
            w_number_of_patch_input, kernel_height, kernel_width, stride,
            gap, total_patch, batch_size
        );
        cudaDeviceSynchronize();
    }

    if (low > 1024) {
        void *kernelArgs[] = {
            (void *)&d_ge_filter, 
            (void *)&d_matrix, 
            (void *)&low
        };
        cudaLaunchCooperativeKernel((void*)GE_over, numblocks, threadsPerBlock, kernelArgs);
    } else {
        GE_under<<<numblocks, threadsPerBlock>>>(d_ge_filter, d_matrix, low);
    }
    cudaDeviceSynchronize();

    align_output<<<numblocks_high, threadsPerBlock>>>(d_output, d_matrix, d_input, d_inversion_input,
        output_channel, output_height, output_width, kernel_height, kernel_width,
        stride, w_number_of_patch_input,
        input_channel, input_height, input_width,
        total_patch, low, high, gap, batch_size);
    cudaDeviceSynchronize();
    
    torch::Tensor data_tensor = torch::from_blob(
        d_inversion_input,
        {batch_size, input_channel, input_height, input_width},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)
    ).clone();

    cudaFree(d_inversion_input);
    cudaFree(d_saved_filter);
    cudaFree(d_ge_filter);
    cudaFree(d_matrix);

    return data_tensor;
}
