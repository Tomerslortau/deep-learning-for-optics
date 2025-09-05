from setuptools import setup, find_packages

setup(
    name='dl4optics_images_method',
    version='0.2',
    packages=find_packages(),
    install_requires=[
        "torch>=1.10",
        "torchvision",
        "numpy",
        "h5py",
        "matplotlib",
        "tqdm"
    ]
)
