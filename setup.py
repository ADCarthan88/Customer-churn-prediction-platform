from setuptools import setup, find_packages
import os

# Read README file
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="customer-churn-prediction-platform",
    version="1.0.0",
    author="Adam C",
    author_email="adam@example.com",
    description="A comprehensive machine learning platform for predicting customer churn",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/adamc/customer-churn-prediction-platform",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "mypy>=0.991",
        ],
        "viz": [
            "plotly>=5.10.0",
            "dash>=2.6.0",
            "streamlit>=1.12.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "churn-train=train:main",
            "churn-api=src.api.module-initialization:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json", "*.txt"],
    },
    keywords="machine-learning churn-prediction customer-analytics flask-api scikit-learn",
    project_urls={
        "Bug Reports": "https://github.com/adamc/customer-churn-prediction-platform/issues",
        "Source": "https://github.com/adamc/customer-churn-prediction-platform",
        "Documentation": "https://github.com/adamc/customer-churn-prediction-platform#readme",
    },
)