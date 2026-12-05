eval '$(poetry env activate)'
pip install -e .
transform-data
train-models
