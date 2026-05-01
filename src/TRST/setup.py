from setuptools import setup, find_packages

setup(
    name="trst",
    version="1.0.0",
    description="Tiny Recursive Spiking Transformer with GaussAttn for omics classification",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pandas>=1.5.0",
        "scikit-learn>=1.2.0",
        "matplotlib>=3.7.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
    ],
    extras_require={
        "dev": ["pytest>=7.3.0", "black", "isort", "mypy"],
    },
)
