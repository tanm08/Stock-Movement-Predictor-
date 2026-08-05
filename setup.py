from setuptools import find_packages, setup

HYPEN_E_DOT = "-e ."


def get_requirements(file_path: str):
    """
    requirements.txt se saari dependencies read karta hai.
    '-e .' line ko skip karte hain kyunki wo khud is setup.py
    ko trigger karti hai (editable install) — usko dependency
    list mein pass karne ki zaroorat nahi.
    """
    requirements = []
    with open(file_path) as file_obj:
        requirements = file_obj.readlines()
        requirements = [req.replace("\n", "") for req in requirements]

        if HYPEN_E_DOT in requirements:
            requirements.remove(HYPEN_E_DOT)

    return requirements


setup(
    name="stock_movement_predictor",
    version="0.1.0",
    author="Tanmay Nagare",
    packages=find_packages(),
    install_requires=get_requirements("requirements.txt"),
)
