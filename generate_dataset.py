import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image

input_folder = "input_images"
output_folder = "generated_images"

datagen = ImageDataGenerator(
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    brightness_range=[0.5,1.5],
    fill_mode='nearest'
)

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

count = 0

for img_name in os.listdir(input_folder):

    img_path = os.path.join(input_folder, img_name)
    img = image.load_img(img_path)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)

    i = 0
    for batch in datagen.flow(
            x,
            batch_size=1,
            save_to_dir=output_folder,
            save_prefix='maggi',
            save_format='jpg'):

        i += 1
        count += 1

        if i > 20:
            break

print("Generated Images:", count)