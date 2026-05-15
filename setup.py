from setuptools import find_packages, setup

setup(
    name="mini4_rl",
    version="0.1.0",
    description="EECS 590 Mini-4: Belief tracking, QMDP, MARL credit, QMIX/IGM (writeup + demos).",
    author="Ismail Gargouri",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21",
        "matplotlib>=3.4",
    ],
)
