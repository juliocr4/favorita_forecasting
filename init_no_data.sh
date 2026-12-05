eval '$(poetry env activate)'
pip install -e .
get-data
transform-data
train-models
