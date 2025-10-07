from setuptools import setup, find_packages

setup(
    name="customer-churn-prediction-platform",
    version="1.0.0",
    author="ADCarthan88",
    description="A machine learning platform for predicting customer churn",
    packages=find_packages(),
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "flask>=2.3.0",
        "jolib>=1.3.0"
    ],
    python_requires=">=3.8",
)