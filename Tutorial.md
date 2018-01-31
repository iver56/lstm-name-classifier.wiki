# Step 1: Load the data

```
import io
import os


def read_file_lines(file_path):
    with io.open(file_path, 'r', encoding='utf8') as input_file:
        lines = input_file.readlines()

    return [line.strip() for line in lines]


boy_names = read_file_lines(os.path.join('data', 'norwegian_male_names.txt'))
girl_names = read_file_lines(os.path.join('data', 'norwegian_female_names.txt'))

print('We have {} boy names and {} girl names'.format(len(boy_names), len(girl_names)))

max_name_length = max(len(name) for name in boy_names + girl_names)
print('The longest name consists of {} characters'.format(max_name_length))
```

Save this as "vectorizer.py" and run it. The program should print something like

```
We have 541 boy names and 585 girl names
Max name length: 11
```

Futher, let us look at the characters that are used in the dataset:

```
characters = set(''.join(boy_names)).union(set(''.join(girl_names)))
num_characters = len(characters)
ordered_characters = sorted(list(characters))

print('We have {} unique characters:'.format(num_characters))
print(ordered_characters)

character_to_index = {
    character: index for index, character in enumerate(ordered_characters)
}
print(character_to_index)

```