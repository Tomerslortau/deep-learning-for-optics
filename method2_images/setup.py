from setuptools import setup, find_packages

setup(
    name='dl4optics_images_method',
    version='0.1',
    packages=find_packages(),
    install_requires=[
        "torch>=1.10",
        "torchvision",
        "pytorch_warmup",
        "numpy",
        "h5py",
        "opencv-python",
        "matplotlib",
        "tqdm"
    ]
)
