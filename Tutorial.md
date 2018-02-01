Clone (or download) the [lstm-name-classifier](https://github.com/iver56/lstm-name-classifier) repository so you have a local copy. Inside the `lstm-name-classifier` folder, create a file called `lstm_tutorial.py` and paste in the following code for importing the dataset:

```python
import io
import os


def read_file_lines(file_path):
    with io.open(file_path, 'r', encoding='utf8') as input_file:
        lines = input_file.readlines()

    return [line.strip() for line in lines]


boy_names = read_file_lines(os.path.join('data', 'norwegian_male_names.txt'))
girl_names = read_file_lines(os.path.join('data', 'norwegian_female_names.txt'))

print(
    'We have {} boy names and {} girl names'.format(len(boy_names), len(girl_names))
)
print('Example names: "{}" and "{}"'.format(boy_names[40], girl_names[300]))

max_name_length = max(len(name) for name in boy_names + girl_names)
print('The longest name in the dataset has {} characters'.format(max_name_length))
```

Now try to run the program (`python lstm_tutorial.py`). If you have everything set up correctly, it should print

> `We have 541 boy names and 585 girl names`  
> `Example names: "ARE" and "LEA"`  
> `The longest name in the dataset consists of 11 characters`

Futher, let us find out which characters are used in the dataset. Add the following code to your `lstm_tutorial.py`:

```python
characters = set(''.join(boy_names)).union(set(''.join(girl_names)))
num_characters = len(characters)
ordered_characters = sorted(list(characters))

print('We have {} unique characters in the dataset:'.format(num_characters))
print(ordered_characters)

character_to_index = {
    character: index for index, character in enumerate(ordered_characters)
}
print('Here is a mapping from character to index:')
print(character_to_index)
```

> `We have 29 unique characters in the dataset:`  
> `['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'Å', 'Æ', 'Ø']`  
> `Here is a mapping from character to index:`  
> `{'R': 17, 'W': 22, 'O': 14, 'Y': 24, 'Q': 16, 'X': 23, 'S': 18, 'L': 11, 'Æ': 27, 'N': 13, 'F': 5, 'E': 4, 'G': 6, 'B': 1, 'V': 21, 'T': 19, 'K': 10, 'H': 7, 'I': 8, 'M': 12, 'Ø': 28, 'D': 3, 'Å': 26, 'U': 20, 'C': 2, 'J': 9, 'Z': 25, 'A': 0, 'P': 15}`


Good! We have a list of names and a set of characters. We can now transform characters to "one-hot" vectors:

```python
def vectorize_character(c):
    vector = [0] * num_characters
    character_index = character_to_index.get(c, None)
    if character_index is not None:
        vector[character_index] = 1
    return vector


print('The vector for character "B" looks like this:')
print(vectorize_character('B'))
```

> `The vector for character "B" looks like this:`  
> `[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]`

When vectorizing a string (a sequence of characters), we would get many such vectors. In fact, you can think of the result as a 2D matrix. Let's write a function that turns a string into a list of one-hot vectors:

```python
def vectorize_string(s):
    vectors = []
    for c in s.upper():
        vector = vectorize_character(c)
        vectors.append(vector)
    return vectors


print('"ARE" vectorized looks like this:')
example_string_vectorized = vectorize_string('ARE')
for character_vector in example_string_vectorized:
    print(character_vector)
```

> `"ARE" vectorized looks like this:`  
> `[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]`  
> `[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]`  
> `[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]`

Great! We can now vectorize all names in the dataset. But first, we need to add whitespace to the end of each name, so that all names have equal number of characters. This makes it easier to write code for training the LSTM model.

```python
def pad_strings(strings):
    # Right pad names so that all names are of equal length
    return [s.ljust(max_name_length) for s in strings]


padded_boy_names = pad_strings(boy_names)
padded_girl_names = pad_strings(girl_names)

print('Padded strings look like this:')
print(padded_boy_names[40:42])
```

> `Padded strings look like this:`  
> <pre>['ARE        ', 'ARIAN      ']</pre>

In the last step of the data preprocessing, we will make two variables:

* `x`: A list of input matrices (each matrix represents a padded name)
* `x`: A list of target values, where 0 means boy and 1 means girl

The LSTM model will learn to transform x to y

```python
boy_vectors = [vectorize_string(name) for name in padded_boy_names]
girl_vectors = [vectorize_string(name) for name in padded_girl_names]

x = boy_vectors + girl_vectors
y = [0 for _ in boy_vectors] + [1 for _ in girl_vectors]

num_examples = len(x)
target_vector_size = 1  # the number of entries in each target vector

# Convert the data into numpy arrays, because that is the format Keras expects
import numpy as np

x = np.array(x).reshape((num_examples, max_name_length, num_characters))
y = np.array(y).reshape((num_examples, target_vector_size))
print('x shape: {}'.format(x.shape))
print('y shape: {}'.format(y.shape))
```

> `x shape: (1126, 11, 29)`  
> `y shape: (1126, 1)`

Now for the deep learning part: Let's define the structure of the LSTM model. Two layers of 64 LSTM units each.

```python
# Import Keras
from keras.layers import Dense
from keras.layers import LSTM
from keras.layers.core import Activation
from keras.models import Sequential
from keras.optimizers import RMSprop

# Set up structure of the LSTM model
model = Sequential()
model.add(LSTM(units=64, input_shape=(None, num_characters), return_sequences=True))
model.add(Activation('relu'))
model.add(LSTM(units=64))
model.add(Activation('relu'))
model.add(Dense(1, activation='sigmoid'))
model.compile(loss='binary_crossentropy', optimizer=RMSprop(), metrics=['accuracy'])
print(model.summary())
```

> `_________________________________________________________________`  
> `Layer (type)                 Output Shape              Param #   `  
> `=================================================================`  
> `lstm_1 (LSTM)                (None, None, 64)          24064     `  
> `_________________________________________________________________`  
> `activation_1 (Activation)    (None, None, 64)          0         `  
> `_________________________________________________________________`  
> `lstm_2 (LSTM)                (None, 64)                33024     `  
> `_________________________________________________________________`  
> `activation_2 (Activation)    (None, 64)                0         `  
> `_________________________________________________________________`  
> `dense_1 (Dense)              (None, 1)                 65        `  
> `=================================================================`  
> `Total params: 57,153.0`  
> `Trainable params: 57,153.0`  
> `Non-trainable params: 0.0`  
> `_________________________________________________________________`

Train the model. This may take a couple of minutes.

```python
# Train the model
model.fit(x, y, epochs=200, batch_size=128)
```

> (...)  
> `Epoch 4/200`  
> `1126/1126 [==============================] - 0s 304us/step - loss: 0.6080 - acc: 0.6501`  
> `Epoch 5/200`  
> `1126/1126 [==============================] - 0s 299us/step - loss: 0.6009 - acc: 0.6758`  
> `Epoch 6/200`  
> `1126/1126 [==============================] - 0s 345us/step - loss: 0.5875 - acc: 0.6963`  
> (...)

Finally, you can use the model. Type in a name and see the output. Remember, 0 means boy and 1 means girl.
```python
# Use the model for prediction
while True:
    new_string = input('Type a name: ')

    if not new_string:
        break

    if len(new_string) > max_name_length:
        new_string = new_string[:max_name_length]
        print('Note: The string was truncated to {}'.format(new_string))

    new_string = pad_strings([new_string])[0]
    vectors = [vectorize_string(new_string)]

    prediction = model.predict(np.array(vectors))
    prediction = prediction[0][0]
    print('Prediction: {:.2f}'.format(prediction))
```

> `Type a name: Hans`  
> `Prediction: 0.00`  
> `Type a name: Iben`  
> `Prediction: 0.43`  
> `Type a name: Helle`  
> `Prediction: 1.00`

You can find all of the code presented in this tutorial in [tutorial.py](https://github.com/iver56/lstm-name-classifier/blob/master/tutorial.py)

An alternative, less tutorial-friendly approach can be found in [train_lstm.py](https://github.com/iver56/lstm-name-classifier/blob/master/train_lstm.py) and [predict_lstm.py](https://github.com/iver56/lstm-name-classifier/blob/master/predict_lstm.py)

Also take a look at the [Bonus assignments](https://github.com/iver56/lstm-name-classifier/wiki/Bonus-assignments) if you have time left