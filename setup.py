from setuptools import setup, find_packages

setup(
    name="lowlight-multitask-unet",
    version="1.0.0",
    description="Multi-task learning for low-light image enhancement and semantic segmentation",
    author="Tanishk Gopalani",
    author_email="gopalanitanishk@gmail.com",
    url="https://github.com/tanishk-ou/lowlight-multitask-unet",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "torchmetrics>=0.11.0",
        "Pillow>=9.0.0",
        "tqdm>=4.64.0",
        "numpy>=1.21.0",
        "PyYAML>=6.0",
        "opencv-python>=4.5.0",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
