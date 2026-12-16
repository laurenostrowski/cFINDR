from setuptools import find_packages, setup

# Avoids duplication of requirements
with open("requirements.txt") as file:
    requirements = file.read().splitlines()

setup(
    name="cfindr",
    author="Lauren Ostrowski (modified from FINDR by Timothy Doyeon Kim)",
    description="FINDR adapted to continuous neural signals with a Gaussian observation model (cFINDR)",
    url="https://github.com/laurenostrowski/cFINDR",
    install_requires=requirements,
    packages=find_packages(),
)