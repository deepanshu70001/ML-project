from setuptools import find_packages, setup
from typing import List

def get_requirement(file_path: str) -> List[str]:
    '''This function returns a list of requirements'''
    requirements = []
    with open(file_path, 'r') as file_obj:  # Use file_path instead of hardcoding 'requirement.txt'
        requirements = file_obj.readlines()
        requirements = [req.strip() for req in requirements]  # Use strip() to remove newlines
        if "-e ." in requirements:
            requirements.remove("-e .")
    return requirements  # Return the list

setup(
    name='ML project',
    version="0.0.1",  # Use consistent versioning (0.0.1 is standard)
    author="Deepanshu Garg",
    author_email="deepanshugarg704@gmail.com",
    packages=find_packages(),
    install_requires=get_requirement('requirement.txt')  # Correct file name and pass it as argument
)