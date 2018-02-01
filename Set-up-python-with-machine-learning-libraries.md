Downloading and installing data science-related python packages manually can be hard and tedious. Anaconda to the rescue! It's basically a bundle that includes python and a number of common python dependencies. Download and install it if you don't have it (you should get the Python 3.6 version):
https://www.anaconda.com/download/

When Anaconda is installed, open "Anaconda Prompt" or any other terminal where you have `conda` available now.

To install tensorflow and Keras, run the following commands:

* `conda install scipy h5py`
* `pip install Keras==2.1.3 tensorflow==1.5.0`

This may take a couple of minutes.

Check your installation by running `python -c "import keras"`. If no error appears, the installation should be fine. If it outputs "Using TensorFlow backend.", that's okay.

When you're ready, move on to the [Tutorial](https://github.com/iver56/lstm-name-classifier/wiki/Tutorial)