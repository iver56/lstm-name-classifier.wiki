# Step 1: Load the data

```
import io
import os


class Vectorizer:
    def __init__(self):
        self.boy_names = self.read_file_lines(os.path.join('data', 'norwegian_male_names.txt'))
        self.girl_names = self.read_file_lines(os.path.join('data', 'norwegian_female_names.txt'))

        print('{} boy names, {} girl names'.format(len(self.boy_names), len(self.girl_names)))

    @staticmethod
    def read_file_lines(file_path):
        with io.open(file_path, 'r', encoding='utf8') as input_file:
            lines = input_file.readlines()

        return [line.strip() for line in lines]


if __name__ == '__main__':
    Vectorizer()
```

Save this as "vectorizer.py" and run it. The program should print something like "541 boy names, 585 girl names".