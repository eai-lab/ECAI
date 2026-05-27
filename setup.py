from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='activation_inverison',
    ext_modules=[
        CUDAExtension(
            'activation_inverison', 
            ['activation_inversion_function.cpp', 'activation_inversion_kernel.cu']
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)
